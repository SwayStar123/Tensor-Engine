// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.InitLimit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.DepthRay.Basic public import TensorEngine.Proofs.DepthRay.StreamScale public import TensorEngine.Proofs.Limits.Gaussian public import TensorEngine.Proofs.Programs.Stability.Basic public import TensorEngine.Proofs.Programs.Stability.Tail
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
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesLit(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_qseq(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_qseq___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "DepthRay"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(137, 90, 149, 78, 6, 65, 201, 121)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "InitLimit"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value),LEAN_SCALAR_PTR_LITERAL(204, 19, 158, 22, 204, 120, 20, 160)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(205, 182, 16, 208, 57, 28, 202, 197)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(222, 185, 92, 167, 116, 65, 97, 175)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(200, 243, 150, 189, 168, 107, 16, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 6, .m_data = "termνI"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__13_value),LEAN_SCALAR_PTR_LITERAL(9, 112, 223, 98, 59, 250, 149, 171)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 2, .m_data = "νI"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__16_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__17_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "stdG"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(150, 186, 88, 195, 196, 247, 16, 111)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(130, 169, 209, 151, 46, 145, 162, 202)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__12_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__19_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__21_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(158, 136, 98, 94, 174, 84, 144, 236)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__23_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__24_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "ProbabilityTheory"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(54, 221, 47, 243, 142, 200, 232, 123)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__26_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__27_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "MeasureTheory"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__28_value),LEAN_SCALAR_PTR_LITERAL(15, 237, 169, 28, 227, 202, 14, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__29_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__31_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__27_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__31_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__32_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__24_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__32_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Idx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34_value),LEAN_SCALAR_PTR_LITERAL(84, 146, 51, 192, 45, 153, 71, 68)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34_value),LEAN_SCALAR_PTR_LITERAL(64, 225, 79, 217, 39, 58, 111, 69)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__38_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__39_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "M"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40_value),LEAN_SCALAR_PTR_LITERAL(171, 21, 228, 51, 245, 51, 142, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40_value),LEAN_SCALAR_PTR_LITERAL(171, 21, 228, 51, 245, 51, 142, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__43_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__43_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44_value),LEAN_SCALAR_PTR_LITERAL(238, 155, 141, 49, 92, 29, 169, 235)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__45_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__45_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(169, 230, 57, 89, 45, 209, 201, 128)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__46_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value),LEAN_SCALAR_PTR_LITERAL(58, 71, 255, 207, 82, 119, 30, 228)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__47_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(60, 132, 140, 132, 60, 10, 106, 157)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__48_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value),LEAN_SCALAR_PTR_LITERAL(221, 11, 22, 194, 131, 89, 127, 240)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__49_value),((lean_object*)(((size_t)(204054357) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(86, 155, 89, 119, 232, 216, 87, 218)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__50_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__50_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(241, 215, 57, 25, 86, 112, 91, 203)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__52_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(9, 155, 59, 125, 16, 47, 21, 246)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__54_value),((lean_object*)(((size_t)(9) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(26, 206, 164, 235, 96, 238, 12, 161)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__55_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__56_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__57_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "n"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(85, 67, 188, 79, 172, 243, 130, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(85, 67, 188, 79, 172, 243, 130, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__61_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44_value),LEAN_SCALAR_PTR_LITERAL(232, 131, 65, 253, 20, 145, 180, 103)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__62_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(127, 187, 78, 105, 253, 191, 48, 152)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__63_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value),LEAN_SCALAR_PTR_LITERAL(84, 176, 243, 157, 60, 11, 188, 60)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__64_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(202, 236, 119, 180, 195, 230, 39, 135)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__65_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value),LEAN_SCALAR_PTR_LITERAL(203, 35, 255, 216, 115, 45, 35, 65)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(204054357) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(136, 208, 129, 39, 143, 163, 20, 59)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__67_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(175, 30, 159, 135, 132, 238, 243, 196)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__68_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__68_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(23, 144, 249, 20, 127, 211, 5, 18)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__69_value),((lean_object*)(((size_t)(10) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(17, 49, 245, 232, 186, 31, 121, 155)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__70_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__71_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__72_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 6, .m_data = "termγn"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__0_value),LEAN_SCALAR_PTR_LITERAL(235, 61, 168, 29, 185, 103, 169, 227)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 2, .m_data = "γn"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 7, .m_data = "term_×_"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(45, 89, 233, 57, 172, 127, 134, 63)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Fin"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__2_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(62, 91, 162, 2, 110, 238, 123, 219)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__7_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "×"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__0_value),LEAN_SCALAR_PTR_LITERAL(219, 121, 142, 31, 226, 125, 178, 84)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ms"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "Programs.Stab.ms"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Stab"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(72, 45, 51, 245, 37, 112, 170, 180)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(95, 73, 215, 244, 57, 224, 52, 194)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2_value),LEAN_SCALAR_PTR_LITERAL(117, 200, 60, 18, 234, 215, 91, 73)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(36, 167, 109, 18, 166, 148, 74, 33)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2_value),LEAN_SCALAR_PTR_LITERAL(34, 34, 92, 133, 112, 15, 145, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(9, 208, 35, 211, 122, 114, 20, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(1257311966) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(126, 120, 249, 58, 225, 111, 69, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(169, 141, 212, 63, 228, 193, 104, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(65, 212, 127, 250, 180, 14, 215, 175)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__2_value),((lean_object*)(((size_t)(6) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(225, 220, 100, 10, 226, 181, 76, 131)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__3___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(42, 232, 247, 191, 107, 92, 118, 237)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__0_value),LEAN_SCALAR_PTR_LITERAL(226, 43, 106, 71, 208, 130, 136, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(1257311967) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(49, 112, 77, 159, 7, 37, 212, 212)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(82, 96, 60, 196, 101, 110, 206, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(126, 110, 152, 0, 161, 224, 144, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__2_value),((lean_object*)(((size_t)(6) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(202, 10, 64, 207, 129, 234, 1, 237)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__4___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_rowQ(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__0_value),LEAN_SCALAR_PTR_LITERAL(82, 158, 255, 158, 180, 135, 166, 55)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__2__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__2__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__3___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_3"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__0_value),LEAN_SCALAR_PTR_LITERAL(143, 109, 216, 128, 19, 248, 116, 125)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(1257311968) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(171, 180, 222, 124, 136, 212, 135, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(80, 123, 33, 23, 195, 149, 177, 150)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(84, 40, 227, 35, 185, 79, 113, 46)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__2_value),((lean_object*)(((size_t)(6) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(168, 15, 166, 50, 202, 164, 170, 36)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__5___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_3"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__0_value),LEAN_SCALAR_PTR_LITERAL(200, 108, 170, 97, 66, 120, 101, 155)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__3__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__3__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__4___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_4"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__0_value),LEAN_SCALAR_PTR_LITERAL(20, 241, 250, 149, 211, 119, 106, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(1257311969) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(245, 150, 202, 173, 209, 120, 115, 207)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(102, 131, 91, 255, 198, 42, 149, 244)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(26, 201, 84, 18, 185, 79, 149, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__2_value),((lean_object*)(((size_t)(6) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(190, 172, 19, 8, 49, 254, 246, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__6___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_4"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__0_value),LEAN_SCALAR_PTR_LITERAL(66, 85, 93, 2, 194, 40, 247, 25)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__4__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__4__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__5___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termνI_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(224, 202, 190, 158, 129, 91, 99, 216)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__16_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "term_*_"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(166, 30, 182, 203, 156, 152, 64, 201)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "num"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(227, 68, 22, 222, 47, 51, 204, 84)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "*"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "L"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(177, 109, 157, 99, 170, 114, 243, 148)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(177, 109, 157, 99, 170, 114, 243, 148)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__44_value),LEAN_SCALAR_PTR_LITERAL(28, 228, 238, 215, 143, 34, 241, 112)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__2_value),LEAN_SCALAR_PTR_LITERAL(3, 243, 108, 153, 209, 22, 231, 225)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__4_value),LEAN_SCALAR_PTR_LITERAL(216, 239, 130, 30, 32, 234, 40, 78)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__6_value),LEAN_SCALAR_PTR_LITERAL(70, 39, 26, 151, 21, 199, 88, 212)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__8_value),LEAN_SCALAR_PTR_LITERAL(79, 191, 120, 139, 158, 18, 26, 195)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__14_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__7___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_5"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__0_value),LEAN_SCALAR_PTR_LITERAL(6, 7, 124, 126, 134, 151, 243, 81)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__5__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__5__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__8(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__8___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_5"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__0_value),LEAN_SCALAR_PTR_LITERAL(195, 26, 8, 239, 161, 111, 251, 70)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__5__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__5__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__6___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 8, .m_data = "termγn_6"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__0_value),LEAN_SCALAR_PTR_LITERAL(115, 221, 233, 232, 6, 103, 164, 25)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66_value),((lean_object*)(((size_t)(1257311970) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(64, 197, 96, 162, 85, 134, 232, 46)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(23, 140, 82, 55, 195, 55, 71, 40)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(255, 178, 59, 181, 20, 109, 248, 165)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__2_value),((lean_object*)(((size_t)(6) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(223, 42, 28, 63, 215, 218, 85, 26)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__9(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__9___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termMs_6"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__0_value),LEAN_SCALAR_PTR_LITERAL(179, 50, 49, 52, 185, 171, 149, 209)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__6__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__6__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_qseq(lean_object* v_c_1_, lean_object* v_F_2_, lean_object* v_q0_3_, lean_object* v_x_4_){
_start:
{
lean_object* v_zero_5_; uint8_t v_isZero_6_; 
v_zero_5_ = lean_unsigned_to_nat(0u);
v_isZero_6_ = lean_nat_dec_eq(v_x_4_, v_zero_5_);
if (v_isZero_6_ == 1)
{
lean_dec(v_F_2_);
lean_dec(v_c_1_);
lean_inc(v_q0_3_);
return v_q0_3_;
}
else
{
lean_object* v_one_7_; lean_object* v_n_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___f_13_; lean_object* v___f_14_; 
v_one_7_ = lean_unsigned_to_nat(1u);
v_n_8_ = lean_nat_sub(v_x_4_, v_one_7_);
lean_inc(v_F_2_);
lean_inc(v_c_1_);
v___x_9_ = lp_TensorEngine_TensorEngine_DepthRay_qseq(v_c_1_, v_F_2_, v_q0_3_, v_n_8_);
lean_dec(v_n_8_);
v___x_10_ = lean_unsigned_to_nat(2u);
v___x_11_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_10_, v_c_1_);
lean_inc(v___x_9_);
v___x_12_ = lean_apply_1(v_F_2_, v___x_9_);
v___f_13_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_13_, 0, v___x_11_);
lean_closure_set(v___f_13_, 1, v___x_12_);
v___f_14_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_14_, 0, v___x_9_);
lean_closure_set(v___f_14_, 1, v___f_13_);
return v___f_14_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_qseq___boxed(lean_object* v_c_15_, lean_object* v_F_16_, lean_object* v_q0_17_, lean_object* v_x_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_DepthRay_qseq(v_c_15_, v_F_16_, v_q0_17_, v_x_18_);
lean_dec(v_x_18_);
lean_dec(v_q0_17_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___redArg(lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
lean_object* v_zero_23_; uint8_t v_isZero_24_; 
v_zero_23_ = lean_unsigned_to_nat(0u);
v_isZero_24_ = lean_nat_dec_eq(v_x_20_, v_zero_23_);
if (v_isZero_24_ == 1)
{
lean_object* v___x_25_; lean_object* v___x_26_; 
lean_dec(v_h__2_22_);
v___x_25_ = lean_box(0);
v___x_26_ = lean_apply_1(v_h__1_21_, v___x_25_);
return v___x_26_;
}
else
{
lean_object* v_one_27_; lean_object* v_n_28_; lean_object* v___x_29_; 
lean_dec(v_h__1_21_);
v_one_27_ = lean_unsigned_to_nat(1u);
v_n_28_ = lean_nat_sub(v_x_20_, v_one_27_);
v___x_29_ = lean_apply_1(v_h__2_22_, v_n_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___redArg___boxed(lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___redArg(v_x_30_, v_h__1_31_, v_h__2_32_);
lean_dec(v_x_30_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter(lean_object* v_motive_34_, lean_object* v_x_35_, lean_object* v_h__1_36_, lean_object* v_h__2_37_){
_start:
{
lean_object* v_zero_38_; uint8_t v_isZero_39_; 
v_zero_38_ = lean_unsigned_to_nat(0u);
v_isZero_39_ = lean_nat_dec_eq(v_x_35_, v_zero_38_);
if (v_isZero_39_ == 1)
{
lean_object* v___x_40_; lean_object* v___x_41_; 
lean_dec(v_h__2_37_);
v___x_40_ = lean_box(0);
v___x_41_ = lean_apply_1(v_h__1_36_, v___x_40_);
return v___x_41_;
}
else
{
lean_object* v_one_42_; lean_object* v_n_43_; lean_object* v___x_44_; 
lean_dec(v_h__1_36_);
v_one_42_ = lean_unsigned_to_nat(1u);
v_n_43_ = lean_nat_sub(v_x_35_, v_one_42_);
v___x_44_ = lean_apply_1(v_h__2_37_, v_n_43_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter___boxed(lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_qseq_match__1_splitter(v_motive_45_, v_x_46_, v_h__1_47_, v_h__2_48_);
lean_dec(v_x_46_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg(lean_object* v_Ws_50_, lean_object* v_w_51_, lean_object* v_Z_52_, lean_object* v_p_53_){
_start:
{
lean_object* v_fst_54_; lean_object* v_snd_55_; uint8_t v___x_56_; 
v_fst_54_ = lean_ctor_get(v_p_53_, 0);
v_snd_55_ = lean_ctor_get(v_p_53_, 1);
lean_inc(v_snd_55_);
v___x_56_ = lean_nat_dec_eq(v_fst_54_, v_w_51_);
if (v___x_56_ == 0)
{
lean_object* v___x_57_; 
lean_dec(v_snd_55_);
lean_dec(v_Z_52_);
v___x_57_ = lean_apply_1(v_Ws_50_, v_p_53_);
return v___x_57_;
}
else
{
lean_object* v_fst_58_; lean_object* v_snd_59_; lean_object* v___x_61_; uint8_t v_isShared_62_; uint8_t v_isSharedCheck_67_; 
lean_dec_ref(v_p_53_);
lean_dec(v_Ws_50_);
v_fst_58_ = lean_ctor_get(v_snd_55_, 0);
v_snd_59_ = lean_ctor_get(v_snd_55_, 1);
v_isSharedCheck_67_ = !lean_is_exclusive(v_snd_55_);
if (v_isSharedCheck_67_ == 0)
{
v___x_61_ = v_snd_55_;
v_isShared_62_ = v_isSharedCheck_67_;
goto v_resetjp_60_;
}
else
{
lean_inc(v_snd_59_);
lean_inc(v_fst_58_);
lean_dec(v_snd_55_);
v___x_61_ = lean_box(0);
v_isShared_62_ = v_isSharedCheck_67_;
goto v_resetjp_60_;
}
v_resetjp_60_:
{
lean_object* v___x_64_; 
if (v_isShared_62_ == 0)
{
v___x_64_ = v___x_61_;
goto v_reusejp_63_;
}
else
{
lean_object* v_reuseFailAlloc_66_; 
v_reuseFailAlloc_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_66_, 0, v_fst_58_);
lean_ctor_set(v_reuseFailAlloc_66_, 1, v_snd_59_);
v___x_64_ = v_reuseFailAlloc_66_;
goto v_reusejp_63_;
}
v_reusejp_63_:
{
lean_object* v___x_65_; 
v___x_65_ = lean_apply_1(v_Z_52_, v___x_64_);
return v___x_65_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg___boxed(lean_object* v_Ws_68_, lean_object* v_w_69_, lean_object* v_Z_70_, lean_object* v_p_71_){
_start:
{
lean_object* v_res_72_; 
v_res_72_ = lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg(v_Ws_68_, v_w_69_, v_Z_70_, v_p_71_);
lean_dec(v_w_69_);
return v_res_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk(lean_object* v_M_73_, lean_object* v_n_74_, lean_object* v_Ws_75_, lean_object* v_w_76_, lean_object* v_Z_77_, lean_object* v_p_78_){
_start:
{
lean_object* v___x_79_; 
v___x_79_ = lp_TensorEngine_TensorEngine_DepthRay_setBlk___redArg(v_Ws_75_, v_w_76_, v_Z_77_, v_p_78_);
return v___x_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_setBlk___boxed(lean_object* v_M_80_, lean_object* v_n_81_, lean_object* v_Ws_82_, lean_object* v_w_83_, lean_object* v_Z_84_, lean_object* v_p_85_){
_start:
{
lean_object* v_res_86_; 
v_res_86_ = lp_TensorEngine_TensorEngine_DepthRay_setBlk(v_M_80_, v_n_81_, v_Ws_82_, v_w_83_, v_Z_84_, v_p_85_);
lean_dec(v_w_83_);
lean_dec(v_n_81_);
lean_dec(v_M_80_);
return v_res_86_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6(void){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_138_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__5));
v___x_139_ = l_String_toRawSubstring_x27(v___x_138_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_173_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__21));
v___x_174_ = l_String_toRawSubstring_x27(v___x_173_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; 
v___x_200_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__34));
v___x_201_ = l_String_toRawSubstring_x27(v___x_200_);
return v___x_201_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41(void){
_start:
{
lean_object* v___x_215_; lean_object* v___x_216_; 
v___x_215_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__40));
v___x_216_ = l_String_toRawSubstring_x27(v___x_215_);
return v___x_216_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59(void){
_start:
{
lean_object* v___x_259_; lean_object* v___x_260_; 
v___x_259_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__58));
v___x_260_ = l_String_toRawSubstring_x27(v___x_259_);
return v___x_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1(lean_object* v_x_300_, lean_object* v_a_301_, lean_object* v_a_302_){
_start:
{
lean_object* v___x_303_; lean_object* v___x_304_; uint8_t v___x_305_; 
v___x_303_ = lean_box(0);
v___x_304_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14));
v___x_305_ = l_Lean_Syntax_isOfKind(v_x_300_, v___x_304_);
if (v___x_305_ == 0)
{
lean_object* v___x_306_; lean_object* v___x_307_; 
v___x_306_ = lean_box(1);
v___x_307_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_307_, 0, v___x_306_);
lean_ctor_set(v___x_307_, 1, v_a_302_);
return v___x_307_;
}
else
{
lean_object* v_quotContext_308_; lean_object* v_currMacroScope_309_; lean_object* v_ref_310_; uint8_t v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; lean_object* v___x_328_; lean_object* v___x_329_; lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; 
v_quotContext_308_ = lean_ctor_get(v_a_301_, 1);
v_currMacroScope_309_ = lean_ctor_get(v_a_301_, 2);
v_ref_310_ = lean_ctor_get(v_a_301_, 5);
v___x_311_ = 0;
v___x_312_ = l_Lean_SourceInfo_fromRef(v_ref_310_, v___x_311_);
v___x_313_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_314_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_315_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_309_, 5);
lean_inc_n(v_quotContext_308_, 5);
v___x_316_ = l_Lean_addMacroScope(v_quotContext_308_, v___x_315_, v_currMacroScope_309_);
v___x_317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_312_, 13);
v___x_318_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_318_, 0, v___x_312_);
lean_ctor_set(v___x_318_, 1, v___x_314_);
lean_ctor_set(v___x_318_, 2, v___x_316_);
lean_ctor_set(v___x_318_, 3, v___x_317_);
v___x_319_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_320_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_321_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_322_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_323_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_323_, 0, v___x_312_);
lean_ctor_set(v___x_323_, 1, v___x_322_);
v___x_324_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_325_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_326_ = l_Lean_addMacroScope(v_quotContext_308_, v___x_303_, v_currMacroScope_309_);
v___x_327_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_328_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_328_, 0, v___x_312_);
lean_ctor_set(v___x_328_, 1, v___x_325_);
lean_ctor_set(v___x_328_, 2, v___x_326_);
lean_ctor_set(v___x_328_, 3, v___x_327_);
v___x_329_ = l_Lean_Syntax_node1(v___x_312_, v___x_324_, v___x_328_);
v___x_330_ = l_Lean_Syntax_node2(v___x_312_, v___x_321_, v___x_323_, v___x_329_);
v___x_331_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35);
v___x_332_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36));
v___x_333_ = l_Lean_addMacroScope(v_quotContext_308_, v___x_332_, v_currMacroScope_309_);
v___x_334_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__39));
v___x_335_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_335_, 0, v___x_312_);
lean_ctor_set(v___x_335_, 1, v___x_331_);
lean_ctor_set(v___x_335_, 2, v___x_333_);
lean_ctor_set(v___x_335_, 3, v___x_334_);
v___x_336_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__41);
v___x_337_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__42));
v___x_338_ = l_Lean_addMacroScope(v_quotContext_308_, v___x_337_, v_currMacroScope_309_);
v___x_339_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__57));
v___x_340_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_340_, 0, v___x_312_);
lean_ctor_set(v___x_340_, 1, v___x_336_);
lean_ctor_set(v___x_340_, 2, v___x_338_);
lean_ctor_set(v___x_340_, 3, v___x_339_);
v___x_341_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_342_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_343_ = l_Lean_addMacroScope(v_quotContext_308_, v___x_342_, v_currMacroScope_309_);
v___x_344_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__72));
v___x_345_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_345_, 0, v___x_312_);
lean_ctor_set(v___x_345_, 1, v___x_341_);
lean_ctor_set(v___x_345_, 2, v___x_343_);
lean_ctor_set(v___x_345_, 3, v___x_344_);
v___x_346_ = l_Lean_Syntax_node2(v___x_312_, v___x_319_, v___x_340_, v___x_345_);
v___x_347_ = l_Lean_Syntax_node2(v___x_312_, v___x_313_, v___x_335_, v___x_346_);
v___x_348_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_349_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_349_, 0, v___x_312_);
lean_ctor_set(v___x_349_, 1, v___x_348_);
v___x_350_ = l_Lean_Syntax_node3(v___x_312_, v___x_320_, v___x_330_, v___x_347_, v___x_349_);
v___x_351_ = l_Lean_Syntax_node1(v___x_312_, v___x_319_, v___x_350_);
v___x_352_ = l_Lean_Syntax_node2(v___x_312_, v___x_313_, v___x_318_, v___x_351_);
v___x_353_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_353_, 0, v___x_352_);
lean_ctor_set(v___x_353_, 1, v_a_302_);
return v___x_353_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___boxed(lean_object* v_x_354_, lean_object* v_a_355_, lean_object* v_a_356_){
_start:
{
lean_object* v_res_357_; 
v_res_357_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1(v_x_354_, v_a_355_, v_a_356_);
lean_dec_ref(v_a_355_);
return v_res_357_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1(lean_object* v_x_361_, lean_object* v_a_362_, lean_object* v_a_363_){
_start:
{
lean_object* v___x_364_; uint8_t v___x_365_; 
v___x_364_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_361_);
v___x_365_ = l_Lean_Syntax_isOfKind(v_x_361_, v___x_364_);
if (v___x_365_ == 0)
{
lean_object* v___x_366_; lean_object* v___x_367_; 
lean_dec(v_x_361_);
v___x_366_ = lean_box(0);
v___x_367_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_367_, 0, v___x_366_);
lean_ctor_set(v___x_367_, 1, v_a_363_);
return v___x_367_;
}
else
{
lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; uint8_t v___x_371_; 
v___x_368_ = lean_unsigned_to_nat(0u);
v___x_369_ = l_Lean_Syntax_getArg(v_x_361_, v___x_368_);
v___x_370_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_369_);
v___x_371_ = l_Lean_Syntax_isOfKind(v___x_369_, v___x_370_);
if (v___x_371_ == 0)
{
lean_object* v___x_372_; lean_object* v___x_373_; 
lean_dec(v___x_369_);
lean_dec(v_x_361_);
v___x_372_ = lean_box(0);
v___x_373_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_373_, 0, v___x_372_);
lean_ctor_set(v___x_373_, 1, v_a_363_);
return v___x_373_;
}
else
{
lean_object* v___x_374_; lean_object* v___x_375_; uint8_t v___x_376_; 
v___x_374_ = lean_unsigned_to_nat(1u);
v___x_375_ = l_Lean_Syntax_getArg(v_x_361_, v___x_374_);
lean_dec(v_x_361_);
lean_inc(v___x_375_);
v___x_376_ = l_Lean_Syntax_matchesNull(v___x_375_, v___x_374_);
if (v___x_376_ == 0)
{
lean_object* v___x_377_; lean_object* v___x_378_; 
lean_dec(v___x_375_);
lean_dec(v___x_369_);
v___x_377_ = lean_box(0);
v___x_378_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_378_, 0, v___x_377_);
lean_ctor_set(v___x_378_, 1, v_a_363_);
return v___x_378_;
}
else
{
lean_object* v___x_379_; uint8_t v___x_380_; 
v___x_379_ = l_Lean_Syntax_getArg(v___x_375_, v___x_368_);
lean_dec(v___x_375_);
lean_inc(v___x_379_);
v___x_380_ = l_Lean_Syntax_isOfKind(v___x_379_, v___x_364_);
if (v___x_380_ == 0)
{
lean_object* v___x_381_; lean_object* v___x_382_; 
lean_dec(v___x_379_);
lean_dec(v___x_369_);
v___x_381_ = lean_box(0);
v___x_382_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_382_, 0, v___x_381_);
lean_ctor_set(v___x_382_, 1, v_a_363_);
return v___x_382_;
}
else
{
lean_object* v___x_383_; lean_object* v___x_384_; uint8_t v___x_385_; 
v___x_383_ = l_Lean_Syntax_getArg(v___x_379_, v___x_368_);
v___x_384_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36));
v___x_385_ = l_Lean_Syntax_matchesIdent(v___x_383_, v___x_384_);
lean_dec(v___x_383_);
if (v___x_385_ == 0)
{
lean_object* v___x_386_; lean_object* v___x_387_; 
lean_dec(v___x_379_);
lean_dec(v___x_369_);
v___x_386_ = lean_box(0);
v___x_387_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_387_, 0, v___x_386_);
lean_ctor_set(v___x_387_, 1, v_a_363_);
return v___x_387_;
}
else
{
lean_object* v___x_388_; lean_object* v___x_389_; uint8_t v___x_390_; 
v___x_388_ = l_Lean_Syntax_getArg(v___x_379_, v___x_374_);
lean_dec(v___x_379_);
v___x_389_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_388_);
v___x_390_ = l_Lean_Syntax_matchesNull(v___x_388_, v___x_389_);
if (v___x_390_ == 0)
{
lean_object* v___x_391_; lean_object* v___x_392_; 
lean_dec(v___x_388_);
lean_dec(v___x_369_);
v___x_391_ = lean_box(0);
v___x_392_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_392_, 0, v___x_391_);
lean_ctor_set(v___x_392_, 1, v_a_363_);
return v___x_392_;
}
else
{
lean_object* v___x_393_; lean_object* v___x_394_; uint8_t v___x_395_; 
v___x_393_ = l_Lean_Syntax_getArg(v___x_388_, v___x_368_);
v___x_394_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__42));
v___x_395_ = l_Lean_Syntax_matchesIdent(v___x_393_, v___x_394_);
lean_dec(v___x_393_);
if (v___x_395_ == 0)
{
lean_object* v___x_396_; lean_object* v___x_397_; 
lean_dec(v___x_388_);
lean_dec(v___x_369_);
v___x_396_ = lean_box(0);
v___x_397_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_397_, 0, v___x_396_);
lean_ctor_set(v___x_397_, 1, v_a_363_);
return v___x_397_;
}
else
{
lean_object* v___x_398_; lean_object* v___x_399_; uint8_t v___x_400_; 
v___x_398_ = l_Lean_Syntax_getArg(v___x_388_, v___x_374_);
lean_dec(v___x_388_);
v___x_399_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_400_ = l_Lean_Syntax_matchesIdent(v___x_398_, v___x_399_);
lean_dec(v___x_398_);
if (v___x_400_ == 0)
{
lean_object* v___x_401_; lean_object* v___x_402_; 
lean_dec(v___x_369_);
v___x_401_ = lean_box(0);
v___x_402_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_402_, 0, v___x_401_);
lean_ctor_set(v___x_402_, 1, v_a_363_);
return v___x_402_;
}
else
{
lean_object* v_ref_403_; uint8_t v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; 
v_ref_403_ = l_Lean_replaceRef(v___x_369_, v_a_362_);
lean_dec(v___x_369_);
v___x_404_ = 0;
v___x_405_ = l_Lean_SourceInfo_fromRef(v_ref_403_, v___x_404_);
lean_dec(v_ref_403_);
v___x_406_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__14));
v___x_407_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15));
lean_inc(v___x_405_);
v___x_408_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_408_, 0, v___x_405_);
lean_ctor_set(v___x_408_, 1, v___x_407_);
v___x_409_ = l_Lean_Syntax_node1(v___x_405_, v___x_406_, v___x_408_);
v___x_410_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_410_, 0, v___x_409_);
lean_ctor_set(v___x_410_, 1, v_a_363_);
return v___x_410_;
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___boxed(lean_object* v_x_411_, lean_object* v_a_412_, lean_object* v_a_413_){
_start:
{
lean_object* v_res_414_; 
v_res_414_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1(v_x_411_, v_a_412_, v_a_413_);
lean_dec(v_a_412_);
return v_res_414_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3(void){
_start:
{
lean_object* v___x_431_; lean_object* v___x_432_; 
v___x_431_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__2));
v___x_432_ = l_String_toRawSubstring_x27(v___x_431_);
return v___x_432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1(lean_object* v_x_447_, lean_object* v_a_448_, lean_object* v_a_449_){
_start:
{
lean_object* v___x_450_; lean_object* v___x_451_; uint8_t v___x_452_; 
v___x_450_ = lean_box(0);
v___x_451_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1));
v___x_452_ = l_Lean_Syntax_isOfKind(v_x_447_, v___x_451_);
if (v___x_452_ == 0)
{
lean_object* v___x_453_; lean_object* v___x_454_; 
v___x_453_ = lean_box(1);
v___x_454_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_454_, 0, v___x_453_);
lean_ctor_set(v___x_454_, 1, v_a_449_);
return v___x_454_;
}
else
{
lean_object* v_quotContext_455_; lean_object* v_currMacroScope_456_; lean_object* v_ref_457_; uint8_t v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; 
v_quotContext_455_ = lean_ctor_get(v_a_448_, 1);
v_currMacroScope_456_ = lean_ctor_get(v_a_448_, 2);
v_ref_457_ = lean_ctor_get(v_a_448_, 5);
v___x_458_ = 0;
v___x_459_ = l_Lean_SourceInfo_fromRef(v_ref_457_, v___x_458_);
v___x_460_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_461_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_462_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_456_, 4);
lean_inc_n(v_quotContext_455_, 4);
v___x_463_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_462_, v_currMacroScope_456_);
v___x_464_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_459_, 14);
v___x_465_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_465_, 0, v___x_459_);
lean_ctor_set(v___x_465_, 1, v___x_461_);
lean_ctor_set(v___x_465_, 2, v___x_463_);
lean_ctor_set(v___x_465_, 3, v___x_464_);
v___x_466_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_467_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_468_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_469_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_470_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_470_, 0, v___x_459_);
lean_ctor_set(v___x_470_, 1, v___x_469_);
v___x_471_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_472_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_473_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_450_, v_currMacroScope_456_);
v___x_474_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_475_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_475_, 0, v___x_459_);
lean_ctor_set(v___x_475_, 1, v___x_472_);
lean_ctor_set(v___x_475_, 2, v___x_473_);
lean_ctor_set(v___x_475_, 3, v___x_474_);
v___x_476_ = l_Lean_Syntax_node1(v___x_459_, v___x_471_, v___x_475_);
v___x_477_ = l_Lean_Syntax_node2(v___x_459_, v___x_468_, v___x_470_, v___x_476_);
v___x_478_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_479_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_480_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_481_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_480_, v_currMacroScope_456_);
v___x_482_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_483_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_483_, 0, v___x_459_);
lean_ctor_set(v___x_483_, 1, v___x_479_);
lean_ctor_set(v___x_483_, 2, v___x_481_);
lean_ctor_set(v___x_483_, 3, v___x_482_);
v___x_484_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_485_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_486_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_485_, v_currMacroScope_456_);
v___x_487_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__72));
v___x_488_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_488_, 0, v___x_459_);
lean_ctor_set(v___x_488_, 1, v___x_484_);
lean_ctor_set(v___x_488_, 2, v___x_486_);
lean_ctor_set(v___x_488_, 3, v___x_487_);
v___x_489_ = l_Lean_Syntax_node1(v___x_459_, v___x_466_, v___x_488_);
v___x_490_ = l_Lean_Syntax_node2(v___x_459_, v___x_460_, v___x_483_, v___x_489_);
v___x_491_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_492_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_492_, 0, v___x_459_);
lean_ctor_set(v___x_492_, 1, v___x_491_);
lean_inc(v___x_490_);
v___x_493_ = l_Lean_Syntax_node3(v___x_459_, v___x_478_, v___x_490_, v___x_492_, v___x_490_);
v___x_494_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_495_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_495_, 0, v___x_459_);
lean_ctor_set(v___x_495_, 1, v___x_494_);
v___x_496_ = l_Lean_Syntax_node3(v___x_459_, v___x_467_, v___x_477_, v___x_493_, v___x_495_);
v___x_497_ = l_Lean_Syntax_node1(v___x_459_, v___x_466_, v___x_496_);
v___x_498_ = l_Lean_Syntax_node2(v___x_459_, v___x_460_, v___x_465_, v___x_497_);
v___x_499_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_499_, 0, v___x_498_);
lean_ctor_set(v___x_499_, 1, v_a_449_);
return v___x_499_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___boxed(lean_object* v_x_500_, lean_object* v_a_501_, lean_object* v_a_502_){
_start:
{
lean_object* v_res_503_; 
v_res_503_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1(v_x_500_, v_a_501_, v_a_502_);
lean_dec_ref(v_a_501_);
return v_res_503_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__2(lean_object* v_x_504_, lean_object* v_a_505_, lean_object* v_a_506_){
_start:
{
lean_object* v___x_507_; uint8_t v___x_508_; 
v___x_507_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_504_);
v___x_508_ = l_Lean_Syntax_isOfKind(v_x_504_, v___x_507_);
if (v___x_508_ == 0)
{
lean_object* v___x_509_; lean_object* v___x_510_; 
lean_dec(v_x_504_);
v___x_509_ = lean_box(0);
v___x_510_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_510_, 0, v___x_509_);
lean_ctor_set(v___x_510_, 1, v_a_506_);
return v___x_510_;
}
else
{
lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; uint8_t v___x_514_; 
v___x_511_ = lean_unsigned_to_nat(0u);
v___x_512_ = l_Lean_Syntax_getArg(v_x_504_, v___x_511_);
v___x_513_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_512_);
v___x_514_ = l_Lean_Syntax_isOfKind(v___x_512_, v___x_513_);
if (v___x_514_ == 0)
{
lean_object* v___x_515_; lean_object* v___x_516_; 
lean_dec(v___x_512_);
lean_dec(v_x_504_);
v___x_515_ = lean_box(0);
v___x_516_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_516_, 0, v___x_515_);
lean_ctor_set(v___x_516_, 1, v_a_506_);
return v___x_516_;
}
else
{
lean_object* v___x_517_; lean_object* v___x_518_; uint8_t v___x_519_; 
v___x_517_ = lean_unsigned_to_nat(1u);
v___x_518_ = l_Lean_Syntax_getArg(v_x_504_, v___x_517_);
lean_dec(v_x_504_);
lean_inc(v___x_518_);
v___x_519_ = l_Lean_Syntax_matchesNull(v___x_518_, v___x_517_);
if (v___x_519_ == 0)
{
lean_object* v___x_520_; lean_object* v___x_521_; 
lean_dec(v___x_518_);
lean_dec(v___x_512_);
v___x_520_ = lean_box(0);
v___x_521_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_521_, 0, v___x_520_);
lean_ctor_set(v___x_521_, 1, v_a_506_);
return v___x_521_;
}
else
{
lean_object* v___x_522_; lean_object* v___x_523_; uint8_t v___x_524_; 
v___x_522_ = l_Lean_Syntax_getArg(v___x_518_, v___x_511_);
lean_dec(v___x_518_);
v___x_523_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_522_);
v___x_524_ = l_Lean_Syntax_isOfKind(v___x_522_, v___x_523_);
if (v___x_524_ == 0)
{
lean_object* v___x_525_; lean_object* v___x_526_; 
lean_dec(v___x_522_);
lean_dec(v___x_512_);
v___x_525_ = lean_box(0);
v___x_526_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_526_, 0, v___x_525_);
lean_ctor_set(v___x_526_, 1, v_a_506_);
return v___x_526_;
}
else
{
lean_object* v___x_527_; uint8_t v___x_528_; 
v___x_527_ = l_Lean_Syntax_getArg(v___x_522_, v___x_511_);
lean_inc(v___x_527_);
v___x_528_ = l_Lean_Syntax_isOfKind(v___x_527_, v___x_507_);
if (v___x_528_ == 0)
{
lean_object* v___x_529_; lean_object* v___x_530_; 
lean_dec(v___x_527_);
lean_dec(v___x_522_);
lean_dec(v___x_512_);
v___x_529_ = lean_box(0);
v___x_530_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_530_, 0, v___x_529_);
lean_ctor_set(v___x_530_, 1, v_a_506_);
return v___x_530_;
}
else
{
lean_object* v___x_531_; lean_object* v___x_532_; uint8_t v___x_533_; 
v___x_531_ = l_Lean_Syntax_getArg(v___x_527_, v___x_511_);
v___x_532_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_533_ = l_Lean_Syntax_matchesIdent(v___x_531_, v___x_532_);
lean_dec(v___x_531_);
if (v___x_533_ == 0)
{
lean_object* v___x_534_; lean_object* v___x_535_; 
lean_dec(v___x_527_);
lean_dec(v___x_522_);
lean_dec(v___x_512_);
v___x_534_ = lean_box(0);
v___x_535_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_535_, 0, v___x_534_);
lean_ctor_set(v___x_535_, 1, v_a_506_);
return v___x_535_;
}
else
{
lean_object* v___x_536_; uint8_t v___x_537_; 
v___x_536_ = l_Lean_Syntax_getArg(v___x_527_, v___x_517_);
lean_dec(v___x_527_);
lean_inc(v___x_536_);
v___x_537_ = l_Lean_Syntax_matchesNull(v___x_536_, v___x_517_);
if (v___x_537_ == 0)
{
lean_object* v___x_538_; lean_object* v___x_539_; 
lean_dec(v___x_536_);
lean_dec(v___x_522_);
lean_dec(v___x_512_);
v___x_538_ = lean_box(0);
v___x_539_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_539_, 0, v___x_538_);
lean_ctor_set(v___x_539_, 1, v_a_506_);
return v___x_539_;
}
else
{
lean_object* v___x_540_; lean_object* v___x_541_; uint8_t v___x_542_; 
v___x_540_ = l_Lean_Syntax_getArg(v___x_536_, v___x_511_);
lean_dec(v___x_536_);
v___x_541_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_542_ = l_Lean_Syntax_matchesIdent(v___x_540_, v___x_541_);
lean_dec(v___x_540_);
if (v___x_542_ == 0)
{
lean_object* v___x_543_; lean_object* v___x_544_; 
lean_dec(v___x_522_);
lean_dec(v___x_512_);
v___x_543_ = lean_box(0);
v___x_544_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_544_, 0, v___x_543_);
lean_ctor_set(v___x_544_, 1, v_a_506_);
return v___x_544_;
}
else
{
lean_object* v___x_545_; lean_object* v___x_546_; uint8_t v___x_547_; 
v___x_545_ = lean_unsigned_to_nat(2u);
v___x_546_ = l_Lean_Syntax_getArg(v___x_522_, v___x_545_);
lean_dec(v___x_522_);
lean_inc(v___x_546_);
v___x_547_ = l_Lean_Syntax_isOfKind(v___x_546_, v___x_507_);
if (v___x_547_ == 0)
{
lean_object* v___x_548_; lean_object* v___x_549_; 
lean_dec(v___x_546_);
lean_dec(v___x_512_);
v___x_548_ = lean_box(0);
v___x_549_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_549_, 0, v___x_548_);
lean_ctor_set(v___x_549_, 1, v_a_506_);
return v___x_549_;
}
else
{
lean_object* v___x_550_; uint8_t v___x_551_; 
v___x_550_ = l_Lean_Syntax_getArg(v___x_546_, v___x_511_);
v___x_551_ = l_Lean_Syntax_matchesIdent(v___x_550_, v___x_532_);
lean_dec(v___x_550_);
if (v___x_551_ == 0)
{
lean_object* v___x_552_; lean_object* v___x_553_; 
lean_dec(v___x_546_);
lean_dec(v___x_512_);
v___x_552_ = lean_box(0);
v___x_553_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_553_, 0, v___x_552_);
lean_ctor_set(v___x_553_, 1, v_a_506_);
return v___x_553_;
}
else
{
lean_object* v___x_554_; uint8_t v___x_555_; 
v___x_554_ = l_Lean_Syntax_getArg(v___x_546_, v___x_517_);
lean_dec(v___x_546_);
lean_inc(v___x_554_);
v___x_555_ = l_Lean_Syntax_matchesNull(v___x_554_, v___x_517_);
if (v___x_555_ == 0)
{
lean_object* v___x_556_; lean_object* v___x_557_; 
lean_dec(v___x_554_);
lean_dec(v___x_512_);
v___x_556_ = lean_box(0);
v___x_557_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_557_, 0, v___x_556_);
lean_ctor_set(v___x_557_, 1, v_a_506_);
return v___x_557_;
}
else
{
lean_object* v___x_558_; uint8_t v___x_559_; 
v___x_558_ = l_Lean_Syntax_getArg(v___x_554_, v___x_511_);
lean_dec(v___x_554_);
v___x_559_ = l_Lean_Syntax_matchesIdent(v___x_558_, v___x_541_);
lean_dec(v___x_558_);
if (v___x_559_ == 0)
{
lean_object* v___x_560_; lean_object* v___x_561_; 
lean_dec(v___x_512_);
v___x_560_ = lean_box(0);
v___x_561_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_561_, 0, v___x_560_);
lean_ctor_set(v___x_561_, 1, v_a_506_);
return v___x_561_;
}
else
{
lean_object* v_ref_562_; uint8_t v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; 
v_ref_562_ = l_Lean_replaceRef(v___x_512_, v_a_505_);
lean_dec(v___x_512_);
v___x_563_ = 0;
v___x_564_ = l_Lean_SourceInfo_fromRef(v_ref_562_, v___x_563_);
lean_dec(v_ref_562_);
v___x_565_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__1));
v___x_566_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_564_);
v___x_567_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_567_, 0, v___x_564_);
lean_ctor_set(v___x_567_, 1, v___x_566_);
v___x_568_ = l_Lean_Syntax_node1(v___x_564_, v___x_565_, v___x_567_);
v___x_569_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_569_, 0, v___x_568_);
lean_ctor_set(v___x_569_, 1, v_a_506_);
return v___x_569_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__2___boxed(lean_object* v_x_570_, lean_object* v_a_571_, lean_object* v_a_572_){
_start:
{
lean_object* v_res_573_; 
v_res_573_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__2(v_x_570_, v_a_571_, v_a_572_);
lean_dec(v_a_571_);
return v_res_573_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1(void){
_start:
{
lean_object* v___x_587_; lean_object* v___x_588_; 
v___x_587_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__0));
v___x_588_ = l_String_toRawSubstring_x27(v___x_587_);
return v___x_588_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1(lean_object* v_x_605_, lean_object* v_a_606_, lean_object* v_a_607_){
_start:
{
lean_object* v___x_608_; uint8_t v___x_609_; 
v___x_608_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1));
v___x_609_ = l_Lean_Syntax_isOfKind(v_x_605_, v___x_608_);
if (v___x_609_ == 0)
{
lean_object* v___x_610_; lean_object* v___x_611_; 
v___x_610_ = lean_box(1);
v___x_611_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_611_, 0, v___x_610_);
lean_ctor_set(v___x_611_, 1, v_a_607_);
return v___x_611_;
}
else
{
lean_object* v_quotContext_612_; lean_object* v_currMacroScope_613_; lean_object* v_ref_614_; uint8_t v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; 
v_quotContext_612_ = lean_ctor_get(v_a_606_, 1);
v_currMacroScope_613_ = lean_ctor_get(v_a_606_, 2);
v_ref_614_ = lean_ctor_get(v_a_606_, 5);
v___x_615_ = 0;
v___x_616_ = l_Lean_SourceInfo_fromRef(v_ref_614_, v___x_615_);
v___x_617_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_618_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_613_);
lean_inc(v_quotContext_612_);
v___x_619_ = l_Lean_addMacroScope(v_quotContext_612_, v___x_618_, v_currMacroScope_613_);
v___x_620_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_621_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_621_, 0, v___x_616_);
lean_ctor_set(v___x_621_, 1, v___x_617_);
lean_ctor_set(v___x_621_, 2, v___x_619_);
lean_ctor_set(v___x_621_, 3, v___x_620_);
v___x_622_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_622_, 0, v___x_621_);
lean_ctor_set(v___x_622_, 1, v_a_607_);
return v___x_622_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___boxed(lean_object* v_x_623_, lean_object* v_a_624_, lean_object* v_a_625_){
_start:
{
lean_object* v_res_626_; 
v_res_626_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1(v_x_623_, v_a_624_, v_a_625_);
lean_dec_ref(v_a_624_);
return v_res_626_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__1(lean_object* v_x_627_, lean_object* v_a_628_, lean_object* v_a_629_){
_start:
{
lean_object* v___x_630_; uint8_t v___x_631_; 
v___x_630_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_627_);
v___x_631_ = l_Lean_Syntax_isOfKind(v_x_627_, v___x_630_);
if (v___x_631_ == 0)
{
lean_object* v___x_632_; lean_object* v___x_633_; 
lean_dec(v_x_627_);
v___x_632_ = lean_box(0);
v___x_633_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_633_, 0, v___x_632_);
lean_ctor_set(v___x_633_, 1, v_a_629_);
return v___x_633_;
}
else
{
lean_object* v_ref_634_; uint8_t v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; 
v_ref_634_ = l_Lean_replaceRef(v_x_627_, v_a_628_);
lean_dec(v_x_627_);
v___x_635_ = 0;
v___x_636_ = l_Lean_SourceInfo_fromRef(v_ref_634_, v___x_635_);
lean_dec(v_ref_634_);
v___x_637_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__1));
v___x_638_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_636_);
v___x_639_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_639_, 0, v___x_636_);
lean_ctor_set(v___x_639_, 1, v___x_638_);
v___x_640_ = l_Lean_Syntax_node1(v___x_636_, v___x_637_, v___x_639_);
v___x_641_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_641_, 0, v___x_640_);
lean_ctor_set(v___x_641_, 1, v_a_629_);
return v___x_641_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__1___boxed(lean_object* v_x_642_, lean_object* v_a_643_, lean_object* v_a_644_){
_start:
{
lean_object* v_res_645_; 
v_res_645_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__1(v_x_642_, v_a_643_, v_a_644_);
lean_dec(v_a_643_);
return v_res_645_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1(lean_object* v_x_673_, lean_object* v_a_674_, lean_object* v_a_675_){
_start:
{
lean_object* v___x_676_; lean_object* v___x_677_; uint8_t v___x_678_; 
v___x_676_ = lean_box(0);
v___x_677_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1));
v___x_678_ = l_Lean_Syntax_isOfKind(v_x_673_, v___x_677_);
if (v___x_678_ == 0)
{
lean_object* v___x_679_; lean_object* v___x_680_; 
v___x_679_ = lean_box(1);
v___x_680_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_680_, 0, v___x_679_);
lean_ctor_set(v___x_680_, 1, v_a_675_);
return v___x_680_;
}
else
{
lean_object* v_quotContext_681_; lean_object* v_currMacroScope_682_; lean_object* v_ref_683_; uint8_t v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; 
v_quotContext_681_ = lean_ctor_get(v_a_674_, 1);
v_currMacroScope_682_ = lean_ctor_get(v_a_674_, 2);
v_ref_683_ = lean_ctor_get(v_a_674_, 5);
v___x_684_ = 0;
v___x_685_ = l_Lean_SourceInfo_fromRef(v_ref_683_, v___x_684_);
v___x_686_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_687_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_688_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_682_, 4);
lean_inc_n(v_quotContext_681_, 4);
v___x_689_ = l_Lean_addMacroScope(v_quotContext_681_, v___x_688_, v_currMacroScope_682_);
v___x_690_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_685_, 14);
v___x_691_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_691_, 0, v___x_685_);
lean_ctor_set(v___x_691_, 1, v___x_687_);
lean_ctor_set(v___x_691_, 2, v___x_689_);
lean_ctor_set(v___x_691_, 3, v___x_690_);
v___x_692_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_693_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_694_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_695_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_696_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_696_, 0, v___x_685_);
lean_ctor_set(v___x_696_, 1, v___x_695_);
v___x_697_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_698_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_699_ = l_Lean_addMacroScope(v_quotContext_681_, v___x_676_, v_currMacroScope_682_);
v___x_700_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_701_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_701_, 0, v___x_685_);
lean_ctor_set(v___x_701_, 1, v___x_698_);
lean_ctor_set(v___x_701_, 2, v___x_699_);
lean_ctor_set(v___x_701_, 3, v___x_700_);
v___x_702_ = l_Lean_Syntax_node1(v___x_685_, v___x_697_, v___x_701_);
v___x_703_ = l_Lean_Syntax_node2(v___x_685_, v___x_694_, v___x_696_, v___x_702_);
v___x_704_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_705_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_706_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_707_ = l_Lean_addMacroScope(v_quotContext_681_, v___x_706_, v_currMacroScope_682_);
v___x_708_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_709_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_709_, 0, v___x_685_);
lean_ctor_set(v___x_709_, 1, v___x_705_);
lean_ctor_set(v___x_709_, 2, v___x_707_);
lean_ctor_set(v___x_709_, 3, v___x_708_);
v___x_710_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_711_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_712_ = l_Lean_addMacroScope(v_quotContext_681_, v___x_711_, v_currMacroScope_682_);
v___x_713_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___closed__5));
v___x_714_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_714_, 0, v___x_685_);
lean_ctor_set(v___x_714_, 1, v___x_710_);
lean_ctor_set(v___x_714_, 2, v___x_712_);
lean_ctor_set(v___x_714_, 3, v___x_713_);
v___x_715_ = l_Lean_Syntax_node1(v___x_685_, v___x_692_, v___x_714_);
v___x_716_ = l_Lean_Syntax_node2(v___x_685_, v___x_686_, v___x_709_, v___x_715_);
v___x_717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_718_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_685_);
lean_ctor_set(v___x_718_, 1, v___x_717_);
lean_inc(v___x_716_);
v___x_719_ = l_Lean_Syntax_node3(v___x_685_, v___x_704_, v___x_716_, v___x_718_, v___x_716_);
v___x_720_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_721_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_721_, 0, v___x_685_);
lean_ctor_set(v___x_721_, 1, v___x_720_);
v___x_722_ = l_Lean_Syntax_node3(v___x_685_, v___x_693_, v___x_703_, v___x_719_, v___x_721_);
v___x_723_ = l_Lean_Syntax_node1(v___x_685_, v___x_692_, v___x_722_);
v___x_724_ = l_Lean_Syntax_node2(v___x_685_, v___x_686_, v___x_691_, v___x_723_);
v___x_725_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_725_, 0, v___x_724_);
lean_ctor_set(v___x_725_, 1, v_a_675_);
return v___x_725_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1___boxed(lean_object* v_x_726_, lean_object* v_a_727_, lean_object* v_a_728_){
_start:
{
lean_object* v_res_729_; 
v_res_729_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1__1(v_x_726_, v_a_727_, v_a_728_);
lean_dec_ref(v_a_727_);
return v_res_729_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__3(lean_object* v_x_730_, lean_object* v_a_731_, lean_object* v_a_732_){
_start:
{
lean_object* v___x_733_; uint8_t v___x_734_; 
v___x_733_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_730_);
v___x_734_ = l_Lean_Syntax_isOfKind(v_x_730_, v___x_733_);
if (v___x_734_ == 0)
{
lean_object* v___x_735_; lean_object* v___x_736_; 
lean_dec(v_x_730_);
v___x_735_ = lean_box(0);
v___x_736_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_736_, 0, v___x_735_);
lean_ctor_set(v___x_736_, 1, v_a_732_);
return v___x_736_;
}
else
{
lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; uint8_t v___x_740_; 
v___x_737_ = lean_unsigned_to_nat(0u);
v___x_738_ = l_Lean_Syntax_getArg(v_x_730_, v___x_737_);
v___x_739_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_738_);
v___x_740_ = l_Lean_Syntax_isOfKind(v___x_738_, v___x_739_);
if (v___x_740_ == 0)
{
lean_object* v___x_741_; lean_object* v___x_742_; 
lean_dec(v___x_738_);
lean_dec(v_x_730_);
v___x_741_ = lean_box(0);
v___x_742_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_742_, 0, v___x_741_);
lean_ctor_set(v___x_742_, 1, v_a_732_);
return v___x_742_;
}
else
{
lean_object* v___x_743_; lean_object* v___x_744_; uint8_t v___x_745_; 
v___x_743_ = lean_unsigned_to_nat(1u);
v___x_744_ = l_Lean_Syntax_getArg(v_x_730_, v___x_743_);
lean_dec(v_x_730_);
lean_inc(v___x_744_);
v___x_745_ = l_Lean_Syntax_matchesNull(v___x_744_, v___x_743_);
if (v___x_745_ == 0)
{
lean_object* v___x_746_; lean_object* v___x_747_; 
lean_dec(v___x_744_);
lean_dec(v___x_738_);
v___x_746_ = lean_box(0);
v___x_747_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_747_, 0, v___x_746_);
lean_ctor_set(v___x_747_, 1, v_a_732_);
return v___x_747_;
}
else
{
lean_object* v___x_748_; lean_object* v___x_749_; uint8_t v___x_750_; 
v___x_748_ = l_Lean_Syntax_getArg(v___x_744_, v___x_737_);
lean_dec(v___x_744_);
v___x_749_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_748_);
v___x_750_ = l_Lean_Syntax_isOfKind(v___x_748_, v___x_749_);
if (v___x_750_ == 0)
{
lean_object* v___x_751_; lean_object* v___x_752_; 
lean_dec(v___x_748_);
lean_dec(v___x_738_);
v___x_751_ = lean_box(0);
v___x_752_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_752_, 0, v___x_751_);
lean_ctor_set(v___x_752_, 1, v_a_732_);
return v___x_752_;
}
else
{
lean_object* v___x_753_; uint8_t v___x_754_; 
v___x_753_ = l_Lean_Syntax_getArg(v___x_748_, v___x_737_);
lean_inc(v___x_753_);
v___x_754_ = l_Lean_Syntax_isOfKind(v___x_753_, v___x_733_);
if (v___x_754_ == 0)
{
lean_object* v___x_755_; lean_object* v___x_756_; 
lean_dec(v___x_753_);
lean_dec(v___x_748_);
lean_dec(v___x_738_);
v___x_755_ = lean_box(0);
v___x_756_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_756_, 0, v___x_755_);
lean_ctor_set(v___x_756_, 1, v_a_732_);
return v___x_756_;
}
else
{
lean_object* v___x_757_; lean_object* v___x_758_; uint8_t v___x_759_; 
v___x_757_ = l_Lean_Syntax_getArg(v___x_753_, v___x_737_);
v___x_758_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_759_ = l_Lean_Syntax_matchesIdent(v___x_757_, v___x_758_);
lean_dec(v___x_757_);
if (v___x_759_ == 0)
{
lean_object* v___x_760_; lean_object* v___x_761_; 
lean_dec(v___x_753_);
lean_dec(v___x_748_);
lean_dec(v___x_738_);
v___x_760_ = lean_box(0);
v___x_761_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_761_, 0, v___x_760_);
lean_ctor_set(v___x_761_, 1, v_a_732_);
return v___x_761_;
}
else
{
lean_object* v___x_762_; uint8_t v___x_763_; 
v___x_762_ = l_Lean_Syntax_getArg(v___x_753_, v___x_743_);
lean_dec(v___x_753_);
lean_inc(v___x_762_);
v___x_763_ = l_Lean_Syntax_matchesNull(v___x_762_, v___x_743_);
if (v___x_763_ == 0)
{
lean_object* v___x_764_; lean_object* v___x_765_; 
lean_dec(v___x_762_);
lean_dec(v___x_748_);
lean_dec(v___x_738_);
v___x_764_ = lean_box(0);
v___x_765_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_765_, 0, v___x_764_);
lean_ctor_set(v___x_765_, 1, v_a_732_);
return v___x_765_;
}
else
{
lean_object* v___x_766_; lean_object* v___x_767_; uint8_t v___x_768_; 
v___x_766_ = l_Lean_Syntax_getArg(v___x_762_, v___x_737_);
lean_dec(v___x_762_);
v___x_767_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_768_ = l_Lean_Syntax_matchesIdent(v___x_766_, v___x_767_);
lean_dec(v___x_766_);
if (v___x_768_ == 0)
{
lean_object* v___x_769_; lean_object* v___x_770_; 
lean_dec(v___x_748_);
lean_dec(v___x_738_);
v___x_769_ = lean_box(0);
v___x_770_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_770_, 0, v___x_769_);
lean_ctor_set(v___x_770_, 1, v_a_732_);
return v___x_770_;
}
else
{
lean_object* v___x_771_; lean_object* v___x_772_; uint8_t v___x_773_; 
v___x_771_ = lean_unsigned_to_nat(2u);
v___x_772_ = l_Lean_Syntax_getArg(v___x_748_, v___x_771_);
lean_dec(v___x_748_);
lean_inc(v___x_772_);
v___x_773_ = l_Lean_Syntax_isOfKind(v___x_772_, v___x_733_);
if (v___x_773_ == 0)
{
lean_object* v___x_774_; lean_object* v___x_775_; 
lean_dec(v___x_772_);
lean_dec(v___x_738_);
v___x_774_ = lean_box(0);
v___x_775_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_775_, 0, v___x_774_);
lean_ctor_set(v___x_775_, 1, v_a_732_);
return v___x_775_;
}
else
{
lean_object* v___x_776_; uint8_t v___x_777_; 
v___x_776_ = l_Lean_Syntax_getArg(v___x_772_, v___x_737_);
v___x_777_ = l_Lean_Syntax_matchesIdent(v___x_776_, v___x_758_);
lean_dec(v___x_776_);
if (v___x_777_ == 0)
{
lean_object* v___x_778_; lean_object* v___x_779_; 
lean_dec(v___x_772_);
lean_dec(v___x_738_);
v___x_778_ = lean_box(0);
v___x_779_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_779_, 0, v___x_778_);
lean_ctor_set(v___x_779_, 1, v_a_732_);
return v___x_779_;
}
else
{
lean_object* v___x_780_; uint8_t v___x_781_; 
v___x_780_ = l_Lean_Syntax_getArg(v___x_772_, v___x_743_);
lean_dec(v___x_772_);
lean_inc(v___x_780_);
v___x_781_ = l_Lean_Syntax_matchesNull(v___x_780_, v___x_743_);
if (v___x_781_ == 0)
{
lean_object* v___x_782_; lean_object* v___x_783_; 
lean_dec(v___x_780_);
lean_dec(v___x_738_);
v___x_782_ = lean_box(0);
v___x_783_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_783_, 0, v___x_782_);
lean_ctor_set(v___x_783_, 1, v_a_732_);
return v___x_783_;
}
else
{
lean_object* v___x_784_; uint8_t v___x_785_; 
v___x_784_ = l_Lean_Syntax_getArg(v___x_780_, v___x_737_);
lean_dec(v___x_780_);
v___x_785_ = l_Lean_Syntax_matchesIdent(v___x_784_, v___x_767_);
lean_dec(v___x_784_);
if (v___x_785_ == 0)
{
lean_object* v___x_786_; lean_object* v___x_787_; 
lean_dec(v___x_738_);
v___x_786_ = lean_box(0);
v___x_787_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_787_, 0, v___x_786_);
lean_ctor_set(v___x_787_, 1, v_a_732_);
return v___x_787_;
}
else
{
lean_object* v_ref_788_; uint8_t v___x_789_; lean_object* v___x_790_; lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; 
v_ref_788_ = l_Lean_replaceRef(v___x_738_, v_a_731_);
lean_dec(v___x_738_);
v___x_789_ = 0;
v___x_790_ = l_Lean_SourceInfo_fromRef(v_ref_788_, v___x_789_);
lean_dec(v_ref_788_);
v___x_791_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__1___closed__1));
v___x_792_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_790_);
v___x_793_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_793_, 0, v___x_790_);
lean_ctor_set(v___x_793_, 1, v___x_792_);
v___x_794_ = l_Lean_Syntax_node1(v___x_790_, v___x_791_, v___x_793_);
v___x_795_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_795_, 0, v___x_794_);
lean_ctor_set(v___x_795_, 1, v_a_732_);
return v___x_795_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__3___boxed(lean_object* v_x_796_, lean_object* v_a_797_, lean_object* v_a_798_){
_start:
{
lean_object* v_res_799_; 
v_res_799_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__3(v_x_796_, v_a_797_, v_a_798_);
lean_dec(v_a_797_);
return v_res_799_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1__1(lean_object* v_x_809_, lean_object* v_a_810_, lean_object* v_a_811_){
_start:
{
lean_object* v___x_812_; uint8_t v___x_813_; 
v___x_812_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1));
v___x_813_ = l_Lean_Syntax_isOfKind(v_x_809_, v___x_812_);
if (v___x_813_ == 0)
{
lean_object* v___x_814_; lean_object* v___x_815_; 
v___x_814_ = lean_box(1);
v___x_815_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_815_, 0, v___x_814_);
lean_ctor_set(v___x_815_, 1, v_a_811_);
return v___x_815_;
}
else
{
lean_object* v_quotContext_816_; lean_object* v_currMacroScope_817_; lean_object* v_ref_818_; uint8_t v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; 
v_quotContext_816_ = lean_ctor_get(v_a_810_, 1);
v_currMacroScope_817_ = lean_ctor_get(v_a_810_, 2);
v_ref_818_ = lean_ctor_get(v_a_810_, 5);
v___x_819_ = 0;
v___x_820_ = l_Lean_SourceInfo_fromRef(v_ref_818_, v___x_819_);
v___x_821_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_822_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_817_);
lean_inc(v_quotContext_816_);
v___x_823_ = l_Lean_addMacroScope(v_quotContext_816_, v___x_822_, v_currMacroScope_817_);
v___x_824_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_825_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_825_, 0, v___x_820_);
lean_ctor_set(v___x_825_, 1, v___x_821_);
lean_ctor_set(v___x_825_, 2, v___x_823_);
lean_ctor_set(v___x_825_, 3, v___x_824_);
v___x_826_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_826_, 0, v___x_825_);
lean_ctor_set(v___x_826_, 1, v_a_811_);
return v___x_826_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1__1___boxed(lean_object* v_x_827_, lean_object* v_a_828_, lean_object* v_a_829_){
_start:
{
lean_object* v_res_830_; 
v_res_830_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1__1(v_x_827_, v_a_828_, v_a_829_);
lean_dec_ref(v_a_828_);
return v_res_830_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__2(lean_object* v_x_831_, lean_object* v_a_832_, lean_object* v_a_833_){
_start:
{
lean_object* v___x_834_; uint8_t v___x_835_; 
v___x_834_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_831_);
v___x_835_ = l_Lean_Syntax_isOfKind(v_x_831_, v___x_834_);
if (v___x_835_ == 0)
{
lean_object* v___x_836_; lean_object* v___x_837_; 
lean_dec(v_x_831_);
v___x_836_ = lean_box(0);
v___x_837_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_837_, 0, v___x_836_);
lean_ctor_set(v___x_837_, 1, v_a_833_);
return v___x_837_;
}
else
{
lean_object* v_ref_838_; uint8_t v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; 
v_ref_838_ = l_Lean_replaceRef(v_x_831_, v_a_832_);
lean_dec(v_x_831_);
v___x_839_ = 0;
v___x_840_ = l_Lean_SourceInfo_fromRef(v_ref_838_, v___x_839_);
lean_dec(v_ref_838_);
v___x_841_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__1___closed__1));
v___x_842_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_840_);
v___x_843_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_843_, 0, v___x_840_);
lean_ctor_set(v___x_843_, 1, v___x_842_);
v___x_844_ = l_Lean_Syntax_node1(v___x_840_, v___x_841_, v___x_843_);
v___x_845_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_845_, 0, v___x_844_);
lean_ctor_set(v___x_845_, 1, v_a_833_);
return v___x_845_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__2___boxed(lean_object* v_x_846_, lean_object* v_a_847_, lean_object* v_a_848_){
_start:
{
lean_object* v_res_849_; 
v_res_849_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__2(v_x_846_, v_a_847_, v_a_848_);
lean_dec(v_a_847_);
return v_res_849_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1(lean_object* v_x_877_, lean_object* v_a_878_, lean_object* v_a_879_){
_start:
{
lean_object* v___x_880_; lean_object* v___x_881_; uint8_t v___x_882_; 
v___x_880_ = lean_box(0);
v___x_881_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1));
v___x_882_ = l_Lean_Syntax_isOfKind(v_x_877_, v___x_881_);
if (v___x_882_ == 0)
{
lean_object* v___x_883_; lean_object* v___x_884_; 
v___x_883_ = lean_box(1);
v___x_884_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_884_, 0, v___x_883_);
lean_ctor_set(v___x_884_, 1, v_a_879_);
return v___x_884_;
}
else
{
lean_object* v_quotContext_885_; lean_object* v_currMacroScope_886_; lean_object* v_ref_887_; uint8_t v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; lean_object* v___x_906_; lean_object* v___x_907_; lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; lean_object* v___x_926_; lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; 
v_quotContext_885_ = lean_ctor_get(v_a_878_, 1);
v_currMacroScope_886_ = lean_ctor_get(v_a_878_, 2);
v_ref_887_ = lean_ctor_get(v_a_878_, 5);
v___x_888_ = 0;
v___x_889_ = l_Lean_SourceInfo_fromRef(v_ref_887_, v___x_888_);
v___x_890_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_891_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_892_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_886_, 4);
lean_inc_n(v_quotContext_885_, 4);
v___x_893_ = l_Lean_addMacroScope(v_quotContext_885_, v___x_892_, v_currMacroScope_886_);
v___x_894_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_889_, 14);
v___x_895_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_895_, 0, v___x_889_);
lean_ctor_set(v___x_895_, 1, v___x_891_);
lean_ctor_set(v___x_895_, 2, v___x_893_);
lean_ctor_set(v___x_895_, 3, v___x_894_);
v___x_896_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_897_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_898_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_899_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_900_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_900_, 0, v___x_889_);
lean_ctor_set(v___x_900_, 1, v___x_899_);
v___x_901_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_902_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_903_ = l_Lean_addMacroScope(v_quotContext_885_, v___x_880_, v_currMacroScope_886_);
v___x_904_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_905_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_905_, 0, v___x_889_);
lean_ctor_set(v___x_905_, 1, v___x_902_);
lean_ctor_set(v___x_905_, 2, v___x_903_);
lean_ctor_set(v___x_905_, 3, v___x_904_);
v___x_906_ = l_Lean_Syntax_node1(v___x_889_, v___x_901_, v___x_905_);
v___x_907_ = l_Lean_Syntax_node2(v___x_889_, v___x_898_, v___x_900_, v___x_906_);
v___x_908_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_909_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_910_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_911_ = l_Lean_addMacroScope(v_quotContext_885_, v___x_910_, v_currMacroScope_886_);
v___x_912_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_913_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_913_, 0, v___x_889_);
lean_ctor_set(v___x_913_, 1, v___x_909_);
lean_ctor_set(v___x_913_, 2, v___x_911_);
lean_ctor_set(v___x_913_, 3, v___x_912_);
v___x_914_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_915_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_916_ = l_Lean_addMacroScope(v_quotContext_885_, v___x_915_, v_currMacroScope_886_);
v___x_917_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___closed__5));
v___x_918_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_918_, 0, v___x_889_);
lean_ctor_set(v___x_918_, 1, v___x_914_);
lean_ctor_set(v___x_918_, 2, v___x_916_);
lean_ctor_set(v___x_918_, 3, v___x_917_);
v___x_919_ = l_Lean_Syntax_node1(v___x_889_, v___x_896_, v___x_918_);
v___x_920_ = l_Lean_Syntax_node2(v___x_889_, v___x_890_, v___x_913_, v___x_919_);
v___x_921_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_922_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_922_, 0, v___x_889_);
lean_ctor_set(v___x_922_, 1, v___x_921_);
lean_inc(v___x_920_);
v___x_923_ = l_Lean_Syntax_node3(v___x_889_, v___x_908_, v___x_920_, v___x_922_, v___x_920_);
v___x_924_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_925_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_925_, 0, v___x_889_);
lean_ctor_set(v___x_925_, 1, v___x_924_);
v___x_926_ = l_Lean_Syntax_node3(v___x_889_, v___x_897_, v___x_907_, v___x_923_, v___x_925_);
v___x_927_ = l_Lean_Syntax_node1(v___x_889_, v___x_896_, v___x_926_);
v___x_928_ = l_Lean_Syntax_node2(v___x_889_, v___x_890_, v___x_895_, v___x_927_);
v___x_929_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_929_, 0, v___x_928_);
lean_ctor_set(v___x_929_, 1, v_a_879_);
return v___x_929_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1___boxed(lean_object* v_x_930_, lean_object* v_a_931_, lean_object* v_a_932_){
_start:
{
lean_object* v_res_933_; 
v_res_933_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__2__1(v_x_930_, v_a_931_, v_a_932_);
lean_dec_ref(v_a_931_);
return v_res_933_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__4(lean_object* v_x_934_, lean_object* v_a_935_, lean_object* v_a_936_){
_start:
{
lean_object* v___x_937_; uint8_t v___x_938_; 
v___x_937_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_934_);
v___x_938_ = l_Lean_Syntax_isOfKind(v_x_934_, v___x_937_);
if (v___x_938_ == 0)
{
lean_object* v___x_939_; lean_object* v___x_940_; 
lean_dec(v_x_934_);
v___x_939_ = lean_box(0);
v___x_940_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_940_, 0, v___x_939_);
lean_ctor_set(v___x_940_, 1, v_a_936_);
return v___x_940_;
}
else
{
lean_object* v___x_941_; lean_object* v___x_942_; lean_object* v___x_943_; uint8_t v___x_944_; 
v___x_941_ = lean_unsigned_to_nat(0u);
v___x_942_ = l_Lean_Syntax_getArg(v_x_934_, v___x_941_);
v___x_943_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_942_);
v___x_944_ = l_Lean_Syntax_isOfKind(v___x_942_, v___x_943_);
if (v___x_944_ == 0)
{
lean_object* v___x_945_; lean_object* v___x_946_; 
lean_dec(v___x_942_);
lean_dec(v_x_934_);
v___x_945_ = lean_box(0);
v___x_946_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_946_, 0, v___x_945_);
lean_ctor_set(v___x_946_, 1, v_a_936_);
return v___x_946_;
}
else
{
lean_object* v___x_947_; lean_object* v___x_948_; uint8_t v___x_949_; 
v___x_947_ = lean_unsigned_to_nat(1u);
v___x_948_ = l_Lean_Syntax_getArg(v_x_934_, v___x_947_);
lean_dec(v_x_934_);
lean_inc(v___x_948_);
v___x_949_ = l_Lean_Syntax_matchesNull(v___x_948_, v___x_947_);
if (v___x_949_ == 0)
{
lean_object* v___x_950_; lean_object* v___x_951_; 
lean_dec(v___x_948_);
lean_dec(v___x_942_);
v___x_950_ = lean_box(0);
v___x_951_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_951_, 0, v___x_950_);
lean_ctor_set(v___x_951_, 1, v_a_936_);
return v___x_951_;
}
else
{
lean_object* v___x_952_; lean_object* v___x_953_; uint8_t v___x_954_; 
v___x_952_ = l_Lean_Syntax_getArg(v___x_948_, v___x_941_);
lean_dec(v___x_948_);
v___x_953_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_952_);
v___x_954_ = l_Lean_Syntax_isOfKind(v___x_952_, v___x_953_);
if (v___x_954_ == 0)
{
lean_object* v___x_955_; lean_object* v___x_956_; 
lean_dec(v___x_952_);
lean_dec(v___x_942_);
v___x_955_ = lean_box(0);
v___x_956_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_956_, 0, v___x_955_);
lean_ctor_set(v___x_956_, 1, v_a_936_);
return v___x_956_;
}
else
{
lean_object* v___x_957_; uint8_t v___x_958_; 
v___x_957_ = l_Lean_Syntax_getArg(v___x_952_, v___x_941_);
lean_inc(v___x_957_);
v___x_958_ = l_Lean_Syntax_isOfKind(v___x_957_, v___x_937_);
if (v___x_958_ == 0)
{
lean_object* v___x_959_; lean_object* v___x_960_; 
lean_dec(v___x_957_);
lean_dec(v___x_952_);
lean_dec(v___x_942_);
v___x_959_ = lean_box(0);
v___x_960_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_960_, 0, v___x_959_);
lean_ctor_set(v___x_960_, 1, v_a_936_);
return v___x_960_;
}
else
{
lean_object* v___x_961_; lean_object* v___x_962_; uint8_t v___x_963_; 
v___x_961_ = l_Lean_Syntax_getArg(v___x_957_, v___x_941_);
v___x_962_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_963_ = l_Lean_Syntax_matchesIdent(v___x_961_, v___x_962_);
lean_dec(v___x_961_);
if (v___x_963_ == 0)
{
lean_object* v___x_964_; lean_object* v___x_965_; 
lean_dec(v___x_957_);
lean_dec(v___x_952_);
lean_dec(v___x_942_);
v___x_964_ = lean_box(0);
v___x_965_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_965_, 0, v___x_964_);
lean_ctor_set(v___x_965_, 1, v_a_936_);
return v___x_965_;
}
else
{
lean_object* v___x_966_; uint8_t v___x_967_; 
v___x_966_ = l_Lean_Syntax_getArg(v___x_957_, v___x_947_);
lean_dec(v___x_957_);
lean_inc(v___x_966_);
v___x_967_ = l_Lean_Syntax_matchesNull(v___x_966_, v___x_947_);
if (v___x_967_ == 0)
{
lean_object* v___x_968_; lean_object* v___x_969_; 
lean_dec(v___x_966_);
lean_dec(v___x_952_);
lean_dec(v___x_942_);
v___x_968_ = lean_box(0);
v___x_969_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_969_, 0, v___x_968_);
lean_ctor_set(v___x_969_, 1, v_a_936_);
return v___x_969_;
}
else
{
lean_object* v___x_970_; lean_object* v___x_971_; uint8_t v___x_972_; 
v___x_970_ = l_Lean_Syntax_getArg(v___x_966_, v___x_941_);
lean_dec(v___x_966_);
v___x_971_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_972_ = l_Lean_Syntax_matchesIdent(v___x_970_, v___x_971_);
lean_dec(v___x_970_);
if (v___x_972_ == 0)
{
lean_object* v___x_973_; lean_object* v___x_974_; 
lean_dec(v___x_952_);
lean_dec(v___x_942_);
v___x_973_ = lean_box(0);
v___x_974_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_974_, 0, v___x_973_);
lean_ctor_set(v___x_974_, 1, v_a_936_);
return v___x_974_;
}
else
{
lean_object* v___x_975_; lean_object* v___x_976_; uint8_t v___x_977_; 
v___x_975_ = lean_unsigned_to_nat(2u);
v___x_976_ = l_Lean_Syntax_getArg(v___x_952_, v___x_975_);
lean_dec(v___x_952_);
lean_inc(v___x_976_);
v___x_977_ = l_Lean_Syntax_isOfKind(v___x_976_, v___x_937_);
if (v___x_977_ == 0)
{
lean_object* v___x_978_; lean_object* v___x_979_; 
lean_dec(v___x_976_);
lean_dec(v___x_942_);
v___x_978_ = lean_box(0);
v___x_979_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_979_, 0, v___x_978_);
lean_ctor_set(v___x_979_, 1, v_a_936_);
return v___x_979_;
}
else
{
lean_object* v___x_980_; uint8_t v___x_981_; 
v___x_980_ = l_Lean_Syntax_getArg(v___x_976_, v___x_941_);
v___x_981_ = l_Lean_Syntax_matchesIdent(v___x_980_, v___x_962_);
lean_dec(v___x_980_);
if (v___x_981_ == 0)
{
lean_object* v___x_982_; lean_object* v___x_983_; 
lean_dec(v___x_976_);
lean_dec(v___x_942_);
v___x_982_ = lean_box(0);
v___x_983_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_983_, 0, v___x_982_);
lean_ctor_set(v___x_983_, 1, v_a_936_);
return v___x_983_;
}
else
{
lean_object* v___x_984_; uint8_t v___x_985_; 
v___x_984_ = l_Lean_Syntax_getArg(v___x_976_, v___x_947_);
lean_dec(v___x_976_);
lean_inc(v___x_984_);
v___x_985_ = l_Lean_Syntax_matchesNull(v___x_984_, v___x_947_);
if (v___x_985_ == 0)
{
lean_object* v___x_986_; lean_object* v___x_987_; 
lean_dec(v___x_984_);
lean_dec(v___x_942_);
v___x_986_ = lean_box(0);
v___x_987_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_987_, 0, v___x_986_);
lean_ctor_set(v___x_987_, 1, v_a_936_);
return v___x_987_;
}
else
{
lean_object* v___x_988_; uint8_t v___x_989_; 
v___x_988_ = l_Lean_Syntax_getArg(v___x_984_, v___x_941_);
lean_dec(v___x_984_);
v___x_989_ = l_Lean_Syntax_matchesIdent(v___x_988_, v___x_971_);
lean_dec(v___x_988_);
if (v___x_989_ == 0)
{
lean_object* v___x_990_; lean_object* v___x_991_; 
lean_dec(v___x_942_);
v___x_990_ = lean_box(0);
v___x_991_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_991_, 0, v___x_990_);
lean_ctor_set(v___x_991_, 1, v_a_936_);
return v___x_991_;
}
else
{
lean_object* v_ref_992_; uint8_t v___x_993_; lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; lean_object* v___x_997_; lean_object* v___x_998_; lean_object* v___x_999_; 
v_ref_992_ = l_Lean_replaceRef(v___x_942_, v_a_935_);
lean_dec(v___x_942_);
v___x_993_ = 0;
v___x_994_ = l_Lean_SourceInfo_fromRef(v_ref_992_, v___x_993_);
lean_dec(v_ref_992_);
v___x_995_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__2___closed__1));
v___x_996_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_994_);
v___x_997_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_997_, 0, v___x_994_);
lean_ctor_set(v___x_997_, 1, v___x_996_);
v___x_998_ = l_Lean_Syntax_node1(v___x_994_, v___x_995_, v___x_997_);
v___x_999_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_999_, 0, v___x_998_);
lean_ctor_set(v___x_999_, 1, v_a_936_);
return v___x_999_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__4___boxed(lean_object* v_x_1000_, lean_object* v_a_1001_, lean_object* v_a_1002_){
_start:
{
lean_object* v_res_1003_; 
v_res_1003_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__4(v_x_1000_, v_a_1001_, v_a_1002_);
lean_dec(v_a_1001_);
return v_res_1003_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_rowQ(lean_object* v_a_1004_, lean_object* v_b_1005_, lean_object* v_s_1006_, lean_object* v_g_1007_){
_start:
{
lean_object* v___f_1008_; lean_object* v___x_1009_; lean_object* v___x_1010_; lean_object* v___f_1011_; lean_object* v___f_1012_; lean_object* v___f_1013_; lean_object* v___f_1014_; 
lean_inc(v_g_1007_);
v___f_1008_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_1008_, 0, v_a_1004_);
lean_closure_set(v___f_1008_, 1, v_g_1007_);
v___x_1009_ = lean_unsigned_to_nat(2u);
v___x_1010_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_1009_, v_g_1007_);
v___f_1011_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_1011_, 0, v_s_1006_);
v___f_1012_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_1012_, 0, v___x_1010_);
lean_closure_set(v___f_1012_, 1, v___f_1011_);
v___f_1013_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_1013_, 0, v_b_1005_);
lean_closure_set(v___f_1013_, 1, v___f_1012_);
v___f_1014_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_1014_, 0, v___f_1008_);
lean_closure_set(v___f_1014_, 1, v___f_1013_);
return v___f_1014_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__2__1(lean_object* v_x_1024_, lean_object* v_a_1025_, lean_object* v_a_1026_){
_start:
{
lean_object* v___x_1027_; uint8_t v___x_1028_; 
v___x_1027_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1));
v___x_1028_ = l_Lean_Syntax_isOfKind(v_x_1024_, v___x_1027_);
if (v___x_1028_ == 0)
{
lean_object* v___x_1029_; lean_object* v___x_1030_; 
v___x_1029_ = lean_box(1);
v___x_1030_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1030_, 0, v___x_1029_);
lean_ctor_set(v___x_1030_, 1, v_a_1026_);
return v___x_1030_;
}
else
{
lean_object* v_quotContext_1031_; lean_object* v_currMacroScope_1032_; lean_object* v_ref_1033_; uint8_t v___x_1034_; lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; lean_object* v___x_1039_; lean_object* v___x_1040_; lean_object* v___x_1041_; 
v_quotContext_1031_ = lean_ctor_get(v_a_1025_, 1);
v_currMacroScope_1032_ = lean_ctor_get(v_a_1025_, 2);
v_ref_1033_ = lean_ctor_get(v_a_1025_, 5);
v___x_1034_ = 0;
v___x_1035_ = l_Lean_SourceInfo_fromRef(v_ref_1033_, v___x_1034_);
v___x_1036_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_1037_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_1032_);
lean_inc(v_quotContext_1031_);
v___x_1038_ = l_Lean_addMacroScope(v_quotContext_1031_, v___x_1037_, v_currMacroScope_1032_);
v___x_1039_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_1040_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1040_, 0, v___x_1035_);
lean_ctor_set(v___x_1040_, 1, v___x_1036_);
lean_ctor_set(v___x_1040_, 2, v___x_1038_);
lean_ctor_set(v___x_1040_, 3, v___x_1039_);
v___x_1041_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1041_, 0, v___x_1040_);
lean_ctor_set(v___x_1041_, 1, v_a_1026_);
return v___x_1041_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__2__1___boxed(lean_object* v_x_1042_, lean_object* v_a_1043_, lean_object* v_a_1044_){
_start:
{
lean_object* v_res_1045_; 
v_res_1045_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__2__1(v_x_1042_, v_a_1043_, v_a_1044_);
lean_dec_ref(v_a_1043_);
return v_res_1045_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__3(lean_object* v_x_1046_, lean_object* v_a_1047_, lean_object* v_a_1048_){
_start:
{
lean_object* v___x_1049_; uint8_t v___x_1050_; 
v___x_1049_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_1046_);
v___x_1050_ = l_Lean_Syntax_isOfKind(v_x_1046_, v___x_1049_);
if (v___x_1050_ == 0)
{
lean_object* v___x_1051_; lean_object* v___x_1052_; 
lean_dec(v_x_1046_);
v___x_1051_ = lean_box(0);
v___x_1052_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1052_, 0, v___x_1051_);
lean_ctor_set(v___x_1052_, 1, v_a_1048_);
return v___x_1052_;
}
else
{
lean_object* v_ref_1053_; uint8_t v___x_1054_; lean_object* v___x_1055_; lean_object* v___x_1056_; lean_object* v___x_1057_; lean_object* v___x_1058_; lean_object* v___x_1059_; lean_object* v___x_1060_; 
v_ref_1053_ = l_Lean_replaceRef(v_x_1046_, v_a_1047_);
lean_dec(v_x_1046_);
v___x_1054_ = 0;
v___x_1055_ = l_Lean_SourceInfo_fromRef(v_ref_1053_, v___x_1054_);
lean_dec(v_ref_1053_);
v___x_1056_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__2___closed__1));
v___x_1057_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_1055_);
v___x_1058_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1058_, 0, v___x_1055_);
lean_ctor_set(v___x_1058_, 1, v___x_1057_);
v___x_1059_ = l_Lean_Syntax_node1(v___x_1055_, v___x_1056_, v___x_1058_);
v___x_1060_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1060_, 0, v___x_1059_);
lean_ctor_set(v___x_1060_, 1, v_a_1048_);
return v___x_1060_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__3___boxed(lean_object* v_x_1061_, lean_object* v_a_1062_, lean_object* v_a_1063_){
_start:
{
lean_object* v_res_1064_; 
v_res_1064_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__3(v_x_1061_, v_a_1062_, v_a_1063_);
lean_dec(v_a_1062_);
return v_res_1064_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1(lean_object* v_x_1092_, lean_object* v_a_1093_, lean_object* v_a_1094_){
_start:
{
lean_object* v___x_1095_; lean_object* v___x_1096_; uint8_t v___x_1097_; 
v___x_1095_ = lean_box(0);
v___x_1096_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1));
v___x_1097_ = l_Lean_Syntax_isOfKind(v_x_1092_, v___x_1096_);
if (v___x_1097_ == 0)
{
lean_object* v___x_1098_; lean_object* v___x_1099_; 
v___x_1098_ = lean_box(1);
v___x_1099_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1099_, 0, v___x_1098_);
lean_ctor_set(v___x_1099_, 1, v_a_1094_);
return v___x_1099_;
}
else
{
lean_object* v_quotContext_1100_; lean_object* v_currMacroScope_1101_; lean_object* v_ref_1102_; uint8_t v___x_1103_; lean_object* v___x_1104_; lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; lean_object* v___x_1120_; lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; 
v_quotContext_1100_ = lean_ctor_get(v_a_1093_, 1);
v_currMacroScope_1101_ = lean_ctor_get(v_a_1093_, 2);
v_ref_1102_ = lean_ctor_get(v_a_1093_, 5);
v___x_1103_ = 0;
v___x_1104_ = l_Lean_SourceInfo_fromRef(v_ref_1102_, v___x_1103_);
v___x_1105_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_1106_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_1107_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_1101_, 4);
lean_inc_n(v_quotContext_1100_, 4);
v___x_1108_ = l_Lean_addMacroScope(v_quotContext_1100_, v___x_1107_, v_currMacroScope_1101_);
v___x_1109_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_1104_, 14);
v___x_1110_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1110_, 0, v___x_1104_);
lean_ctor_set(v___x_1110_, 1, v___x_1106_);
lean_ctor_set(v___x_1110_, 2, v___x_1108_);
lean_ctor_set(v___x_1110_, 3, v___x_1109_);
v___x_1111_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_1112_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_1113_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_1114_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_1115_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1115_, 0, v___x_1104_);
lean_ctor_set(v___x_1115_, 1, v___x_1114_);
v___x_1116_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_1117_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_1118_ = l_Lean_addMacroScope(v_quotContext_1100_, v___x_1095_, v_currMacroScope_1101_);
v___x_1119_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_1120_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1120_, 0, v___x_1104_);
lean_ctor_set(v___x_1120_, 1, v___x_1117_);
lean_ctor_set(v___x_1120_, 2, v___x_1118_);
lean_ctor_set(v___x_1120_, 3, v___x_1119_);
v___x_1121_ = l_Lean_Syntax_node1(v___x_1104_, v___x_1116_, v___x_1120_);
v___x_1122_ = l_Lean_Syntax_node2(v___x_1104_, v___x_1113_, v___x_1115_, v___x_1121_);
v___x_1123_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_1124_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_1125_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1126_ = l_Lean_addMacroScope(v_quotContext_1100_, v___x_1125_, v_currMacroScope_1101_);
v___x_1127_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_1128_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1128_, 0, v___x_1104_);
lean_ctor_set(v___x_1128_, 1, v___x_1124_);
lean_ctor_set(v___x_1128_, 2, v___x_1126_);
lean_ctor_set(v___x_1128_, 3, v___x_1127_);
v___x_1129_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_1130_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1131_ = l_Lean_addMacroScope(v_quotContext_1100_, v___x_1130_, v_currMacroScope_1101_);
v___x_1132_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___closed__5));
v___x_1133_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1133_, 0, v___x_1104_);
lean_ctor_set(v___x_1133_, 1, v___x_1129_);
lean_ctor_set(v___x_1133_, 2, v___x_1131_);
lean_ctor_set(v___x_1133_, 3, v___x_1132_);
v___x_1134_ = l_Lean_Syntax_node1(v___x_1104_, v___x_1111_, v___x_1133_);
v___x_1135_ = l_Lean_Syntax_node2(v___x_1104_, v___x_1105_, v___x_1128_, v___x_1134_);
v___x_1136_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_1137_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1137_, 0, v___x_1104_);
lean_ctor_set(v___x_1137_, 1, v___x_1136_);
lean_inc(v___x_1135_);
v___x_1138_ = l_Lean_Syntax_node3(v___x_1104_, v___x_1123_, v___x_1135_, v___x_1137_, v___x_1135_);
v___x_1139_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_1140_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1140_, 0, v___x_1104_);
lean_ctor_set(v___x_1140_, 1, v___x_1139_);
v___x_1141_ = l_Lean_Syntax_node3(v___x_1104_, v___x_1112_, v___x_1122_, v___x_1138_, v___x_1140_);
v___x_1142_ = l_Lean_Syntax_node1(v___x_1104_, v___x_1111_, v___x_1141_);
v___x_1143_ = l_Lean_Syntax_node2(v___x_1104_, v___x_1105_, v___x_1110_, v___x_1142_);
v___x_1144_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1144_, 0, v___x_1143_);
lean_ctor_set(v___x_1144_, 1, v_a_1094_);
return v___x_1144_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1___boxed(lean_object* v_x_1145_, lean_object* v_a_1146_, lean_object* v_a_1147_){
_start:
{
lean_object* v_res_1148_; 
v_res_1148_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__3__1(v_x_1145_, v_a_1146_, v_a_1147_);
lean_dec_ref(v_a_1146_);
return v_res_1148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__5(lean_object* v_x_1149_, lean_object* v_a_1150_, lean_object* v_a_1151_){
_start:
{
lean_object* v___x_1152_; uint8_t v___x_1153_; 
v___x_1152_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_1149_);
v___x_1153_ = l_Lean_Syntax_isOfKind(v_x_1149_, v___x_1152_);
if (v___x_1153_ == 0)
{
lean_object* v___x_1154_; lean_object* v___x_1155_; 
lean_dec(v_x_1149_);
v___x_1154_ = lean_box(0);
v___x_1155_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1155_, 0, v___x_1154_);
lean_ctor_set(v___x_1155_, 1, v_a_1151_);
return v___x_1155_;
}
else
{
lean_object* v___x_1156_; lean_object* v___x_1157_; lean_object* v___x_1158_; uint8_t v___x_1159_; 
v___x_1156_ = lean_unsigned_to_nat(0u);
v___x_1157_ = l_Lean_Syntax_getArg(v_x_1149_, v___x_1156_);
v___x_1158_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_1157_);
v___x_1159_ = l_Lean_Syntax_isOfKind(v___x_1157_, v___x_1158_);
if (v___x_1159_ == 0)
{
lean_object* v___x_1160_; lean_object* v___x_1161_; 
lean_dec(v___x_1157_);
lean_dec(v_x_1149_);
v___x_1160_ = lean_box(0);
v___x_1161_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1161_, 0, v___x_1160_);
lean_ctor_set(v___x_1161_, 1, v_a_1151_);
return v___x_1161_;
}
else
{
lean_object* v___x_1162_; lean_object* v___x_1163_; uint8_t v___x_1164_; 
v___x_1162_ = lean_unsigned_to_nat(1u);
v___x_1163_ = l_Lean_Syntax_getArg(v_x_1149_, v___x_1162_);
lean_dec(v_x_1149_);
lean_inc(v___x_1163_);
v___x_1164_ = l_Lean_Syntax_matchesNull(v___x_1163_, v___x_1162_);
if (v___x_1164_ == 0)
{
lean_object* v___x_1165_; lean_object* v___x_1166_; 
lean_dec(v___x_1163_);
lean_dec(v___x_1157_);
v___x_1165_ = lean_box(0);
v___x_1166_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1166_, 0, v___x_1165_);
lean_ctor_set(v___x_1166_, 1, v_a_1151_);
return v___x_1166_;
}
else
{
lean_object* v___x_1167_; lean_object* v___x_1168_; uint8_t v___x_1169_; 
v___x_1167_ = l_Lean_Syntax_getArg(v___x_1163_, v___x_1156_);
lean_dec(v___x_1163_);
v___x_1168_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_1167_);
v___x_1169_ = l_Lean_Syntax_isOfKind(v___x_1167_, v___x_1168_);
if (v___x_1169_ == 0)
{
lean_object* v___x_1170_; lean_object* v___x_1171_; 
lean_dec(v___x_1167_);
lean_dec(v___x_1157_);
v___x_1170_ = lean_box(0);
v___x_1171_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1171_, 0, v___x_1170_);
lean_ctor_set(v___x_1171_, 1, v_a_1151_);
return v___x_1171_;
}
else
{
lean_object* v___x_1172_; uint8_t v___x_1173_; 
v___x_1172_ = l_Lean_Syntax_getArg(v___x_1167_, v___x_1156_);
lean_inc(v___x_1172_);
v___x_1173_ = l_Lean_Syntax_isOfKind(v___x_1172_, v___x_1152_);
if (v___x_1173_ == 0)
{
lean_object* v___x_1174_; lean_object* v___x_1175_; 
lean_dec(v___x_1172_);
lean_dec(v___x_1167_);
lean_dec(v___x_1157_);
v___x_1174_ = lean_box(0);
v___x_1175_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1175_, 0, v___x_1174_);
lean_ctor_set(v___x_1175_, 1, v_a_1151_);
return v___x_1175_;
}
else
{
lean_object* v___x_1176_; lean_object* v___x_1177_; uint8_t v___x_1178_; 
v___x_1176_ = l_Lean_Syntax_getArg(v___x_1172_, v___x_1156_);
v___x_1177_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1178_ = l_Lean_Syntax_matchesIdent(v___x_1176_, v___x_1177_);
lean_dec(v___x_1176_);
if (v___x_1178_ == 0)
{
lean_object* v___x_1179_; lean_object* v___x_1180_; 
lean_dec(v___x_1172_);
lean_dec(v___x_1167_);
lean_dec(v___x_1157_);
v___x_1179_ = lean_box(0);
v___x_1180_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1180_, 0, v___x_1179_);
lean_ctor_set(v___x_1180_, 1, v_a_1151_);
return v___x_1180_;
}
else
{
lean_object* v___x_1181_; uint8_t v___x_1182_; 
v___x_1181_ = l_Lean_Syntax_getArg(v___x_1172_, v___x_1162_);
lean_dec(v___x_1172_);
lean_inc(v___x_1181_);
v___x_1182_ = l_Lean_Syntax_matchesNull(v___x_1181_, v___x_1162_);
if (v___x_1182_ == 0)
{
lean_object* v___x_1183_; lean_object* v___x_1184_; 
lean_dec(v___x_1181_);
lean_dec(v___x_1167_);
lean_dec(v___x_1157_);
v___x_1183_ = lean_box(0);
v___x_1184_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1184_, 0, v___x_1183_);
lean_ctor_set(v___x_1184_, 1, v_a_1151_);
return v___x_1184_;
}
else
{
lean_object* v___x_1185_; lean_object* v___x_1186_; uint8_t v___x_1187_; 
v___x_1185_ = l_Lean_Syntax_getArg(v___x_1181_, v___x_1156_);
lean_dec(v___x_1181_);
v___x_1186_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1187_ = l_Lean_Syntax_matchesIdent(v___x_1185_, v___x_1186_);
lean_dec(v___x_1185_);
if (v___x_1187_ == 0)
{
lean_object* v___x_1188_; lean_object* v___x_1189_; 
lean_dec(v___x_1167_);
lean_dec(v___x_1157_);
v___x_1188_ = lean_box(0);
v___x_1189_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1189_, 0, v___x_1188_);
lean_ctor_set(v___x_1189_, 1, v_a_1151_);
return v___x_1189_;
}
else
{
lean_object* v___x_1190_; lean_object* v___x_1191_; uint8_t v___x_1192_; 
v___x_1190_ = lean_unsigned_to_nat(2u);
v___x_1191_ = l_Lean_Syntax_getArg(v___x_1167_, v___x_1190_);
lean_dec(v___x_1167_);
lean_inc(v___x_1191_);
v___x_1192_ = l_Lean_Syntax_isOfKind(v___x_1191_, v___x_1152_);
if (v___x_1192_ == 0)
{
lean_object* v___x_1193_; lean_object* v___x_1194_; 
lean_dec(v___x_1191_);
lean_dec(v___x_1157_);
v___x_1193_ = lean_box(0);
v___x_1194_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1194_, 0, v___x_1193_);
lean_ctor_set(v___x_1194_, 1, v_a_1151_);
return v___x_1194_;
}
else
{
lean_object* v___x_1195_; uint8_t v___x_1196_; 
v___x_1195_ = l_Lean_Syntax_getArg(v___x_1191_, v___x_1156_);
v___x_1196_ = l_Lean_Syntax_matchesIdent(v___x_1195_, v___x_1177_);
lean_dec(v___x_1195_);
if (v___x_1196_ == 0)
{
lean_object* v___x_1197_; lean_object* v___x_1198_; 
lean_dec(v___x_1191_);
lean_dec(v___x_1157_);
v___x_1197_ = lean_box(0);
v___x_1198_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1198_, 0, v___x_1197_);
lean_ctor_set(v___x_1198_, 1, v_a_1151_);
return v___x_1198_;
}
else
{
lean_object* v___x_1199_; uint8_t v___x_1200_; 
v___x_1199_ = l_Lean_Syntax_getArg(v___x_1191_, v___x_1162_);
lean_dec(v___x_1191_);
lean_inc(v___x_1199_);
v___x_1200_ = l_Lean_Syntax_matchesNull(v___x_1199_, v___x_1162_);
if (v___x_1200_ == 0)
{
lean_object* v___x_1201_; lean_object* v___x_1202_; 
lean_dec(v___x_1199_);
lean_dec(v___x_1157_);
v___x_1201_ = lean_box(0);
v___x_1202_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1202_, 0, v___x_1201_);
lean_ctor_set(v___x_1202_, 1, v_a_1151_);
return v___x_1202_;
}
else
{
lean_object* v___x_1203_; uint8_t v___x_1204_; 
v___x_1203_ = l_Lean_Syntax_getArg(v___x_1199_, v___x_1156_);
lean_dec(v___x_1199_);
v___x_1204_ = l_Lean_Syntax_matchesIdent(v___x_1203_, v___x_1186_);
lean_dec(v___x_1203_);
if (v___x_1204_ == 0)
{
lean_object* v___x_1205_; lean_object* v___x_1206_; 
lean_dec(v___x_1157_);
v___x_1205_ = lean_box(0);
v___x_1206_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1206_, 0, v___x_1205_);
lean_ctor_set(v___x_1206_, 1, v_a_1151_);
return v___x_1206_;
}
else
{
lean_object* v_ref_1207_; uint8_t v___x_1208_; lean_object* v___x_1209_; lean_object* v___x_1210_; lean_object* v___x_1211_; lean_object* v___x_1212_; lean_object* v___x_1213_; lean_object* v___x_1214_; 
v_ref_1207_ = l_Lean_replaceRef(v___x_1157_, v_a_1150_);
lean_dec(v___x_1157_);
v___x_1208_ = 0;
v___x_1209_ = l_Lean_SourceInfo_fromRef(v_ref_1207_, v___x_1208_);
lean_dec(v_ref_1207_);
v___x_1210_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__3___closed__1));
v___x_1211_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_1209_);
v___x_1212_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1212_, 0, v___x_1209_);
lean_ctor_set(v___x_1212_, 1, v___x_1211_);
v___x_1213_ = l_Lean_Syntax_node1(v___x_1209_, v___x_1210_, v___x_1212_);
v___x_1214_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1214_, 0, v___x_1213_);
lean_ctor_set(v___x_1214_, 1, v_a_1151_);
return v___x_1214_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__5___boxed(lean_object* v_x_1215_, lean_object* v_a_1216_, lean_object* v_a_1217_){
_start:
{
lean_object* v_res_1218_; 
v_res_1218_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__5(v_x_1215_, v_a_1216_, v_a_1217_);
lean_dec(v_a_1216_);
return v_res_1218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__3__1(lean_object* v_x_1228_, lean_object* v_a_1229_, lean_object* v_a_1230_){
_start:
{
lean_object* v___x_1231_; uint8_t v___x_1232_; 
v___x_1231_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1));
v___x_1232_ = l_Lean_Syntax_isOfKind(v_x_1228_, v___x_1231_);
if (v___x_1232_ == 0)
{
lean_object* v___x_1233_; lean_object* v___x_1234_; 
v___x_1233_ = lean_box(1);
v___x_1234_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1234_, 0, v___x_1233_);
lean_ctor_set(v___x_1234_, 1, v_a_1230_);
return v___x_1234_;
}
else
{
lean_object* v_quotContext_1235_; lean_object* v_currMacroScope_1236_; lean_object* v_ref_1237_; uint8_t v___x_1238_; lean_object* v___x_1239_; lean_object* v___x_1240_; lean_object* v___x_1241_; lean_object* v___x_1242_; lean_object* v___x_1243_; lean_object* v___x_1244_; lean_object* v___x_1245_; 
v_quotContext_1235_ = lean_ctor_get(v_a_1229_, 1);
v_currMacroScope_1236_ = lean_ctor_get(v_a_1229_, 2);
v_ref_1237_ = lean_ctor_get(v_a_1229_, 5);
v___x_1238_ = 0;
v___x_1239_ = l_Lean_SourceInfo_fromRef(v_ref_1237_, v___x_1238_);
v___x_1240_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_1241_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_1236_);
lean_inc(v_quotContext_1235_);
v___x_1242_ = l_Lean_addMacroScope(v_quotContext_1235_, v___x_1241_, v_currMacroScope_1236_);
v___x_1243_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_1244_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1244_, 0, v___x_1239_);
lean_ctor_set(v___x_1244_, 1, v___x_1240_);
lean_ctor_set(v___x_1244_, 2, v___x_1242_);
lean_ctor_set(v___x_1244_, 3, v___x_1243_);
v___x_1245_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1245_, 0, v___x_1244_);
lean_ctor_set(v___x_1245_, 1, v_a_1230_);
return v___x_1245_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__3__1___boxed(lean_object* v_x_1246_, lean_object* v_a_1247_, lean_object* v_a_1248_){
_start:
{
lean_object* v_res_1249_; 
v_res_1249_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__3__1(v_x_1246_, v_a_1247_, v_a_1248_);
lean_dec_ref(v_a_1247_);
return v_res_1249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__4(lean_object* v_x_1250_, lean_object* v_a_1251_, lean_object* v_a_1252_){
_start:
{
lean_object* v___x_1253_; uint8_t v___x_1254_; 
v___x_1253_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_1250_);
v___x_1254_ = l_Lean_Syntax_isOfKind(v_x_1250_, v___x_1253_);
if (v___x_1254_ == 0)
{
lean_object* v___x_1255_; lean_object* v___x_1256_; 
lean_dec(v_x_1250_);
v___x_1255_ = lean_box(0);
v___x_1256_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1256_, 0, v___x_1255_);
lean_ctor_set(v___x_1256_, 1, v_a_1252_);
return v___x_1256_;
}
else
{
lean_object* v_ref_1257_; uint8_t v___x_1258_; lean_object* v___x_1259_; lean_object* v___x_1260_; lean_object* v___x_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; lean_object* v___x_1264_; 
v_ref_1257_ = l_Lean_replaceRef(v_x_1250_, v_a_1251_);
lean_dec(v_x_1250_);
v___x_1258_ = 0;
v___x_1259_ = l_Lean_SourceInfo_fromRef(v_ref_1257_, v___x_1258_);
lean_dec(v_ref_1257_);
v___x_1260_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__3___closed__1));
v___x_1261_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_1259_);
v___x_1262_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1262_, 0, v___x_1259_);
lean_ctor_set(v___x_1262_, 1, v___x_1261_);
v___x_1263_ = l_Lean_Syntax_node1(v___x_1259_, v___x_1260_, v___x_1262_);
v___x_1264_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1264_, 0, v___x_1263_);
lean_ctor_set(v___x_1264_, 1, v_a_1252_);
return v___x_1264_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__4___boxed(lean_object* v_x_1265_, lean_object* v_a_1266_, lean_object* v_a_1267_){
_start:
{
lean_object* v_res_1268_; 
v_res_1268_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__4(v_x_1265_, v_a_1266_, v_a_1267_);
lean_dec(v_a_1266_);
return v_res_1268_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1(lean_object* v_x_1296_, lean_object* v_a_1297_, lean_object* v_a_1298_){
_start:
{
lean_object* v___x_1299_; lean_object* v___x_1300_; uint8_t v___x_1301_; 
v___x_1299_ = lean_box(0);
v___x_1300_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1));
v___x_1301_ = l_Lean_Syntax_isOfKind(v_x_1296_, v___x_1300_);
if (v___x_1301_ == 0)
{
lean_object* v___x_1302_; lean_object* v___x_1303_; 
v___x_1302_ = lean_box(1);
v___x_1303_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1303_, 0, v___x_1302_);
lean_ctor_set(v___x_1303_, 1, v_a_1298_);
return v___x_1303_;
}
else
{
lean_object* v_quotContext_1304_; lean_object* v_currMacroScope_1305_; lean_object* v_ref_1306_; uint8_t v___x_1307_; lean_object* v___x_1308_; lean_object* v___x_1309_; lean_object* v___x_1310_; lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; lean_object* v___x_1314_; lean_object* v___x_1315_; lean_object* v___x_1316_; lean_object* v___x_1317_; lean_object* v___x_1318_; lean_object* v___x_1319_; lean_object* v___x_1320_; lean_object* v___x_1321_; lean_object* v___x_1322_; lean_object* v___x_1323_; lean_object* v___x_1324_; lean_object* v___x_1325_; lean_object* v___x_1326_; lean_object* v___x_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; lean_object* v___x_1330_; lean_object* v___x_1331_; lean_object* v___x_1332_; lean_object* v___x_1333_; lean_object* v___x_1334_; lean_object* v___x_1335_; lean_object* v___x_1336_; lean_object* v___x_1337_; lean_object* v___x_1338_; lean_object* v___x_1339_; lean_object* v___x_1340_; lean_object* v___x_1341_; lean_object* v___x_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; lean_object* v___x_1345_; lean_object* v___x_1346_; lean_object* v___x_1347_; lean_object* v___x_1348_; 
v_quotContext_1304_ = lean_ctor_get(v_a_1297_, 1);
v_currMacroScope_1305_ = lean_ctor_get(v_a_1297_, 2);
v_ref_1306_ = lean_ctor_get(v_a_1297_, 5);
v___x_1307_ = 0;
v___x_1308_ = l_Lean_SourceInfo_fromRef(v_ref_1306_, v___x_1307_);
v___x_1309_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_1310_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_1311_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_1305_, 4);
lean_inc_n(v_quotContext_1304_, 4);
v___x_1312_ = l_Lean_addMacroScope(v_quotContext_1304_, v___x_1311_, v_currMacroScope_1305_);
v___x_1313_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_1308_, 14);
v___x_1314_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1314_, 0, v___x_1308_);
lean_ctor_set(v___x_1314_, 1, v___x_1310_);
lean_ctor_set(v___x_1314_, 2, v___x_1312_);
lean_ctor_set(v___x_1314_, 3, v___x_1313_);
v___x_1315_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_1316_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_1317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_1318_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_1319_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1319_, 0, v___x_1308_);
lean_ctor_set(v___x_1319_, 1, v___x_1318_);
v___x_1320_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_1321_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_1322_ = l_Lean_addMacroScope(v_quotContext_1304_, v___x_1299_, v_currMacroScope_1305_);
v___x_1323_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_1324_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1324_, 0, v___x_1308_);
lean_ctor_set(v___x_1324_, 1, v___x_1321_);
lean_ctor_set(v___x_1324_, 2, v___x_1322_);
lean_ctor_set(v___x_1324_, 3, v___x_1323_);
v___x_1325_ = l_Lean_Syntax_node1(v___x_1308_, v___x_1320_, v___x_1324_);
v___x_1326_ = l_Lean_Syntax_node2(v___x_1308_, v___x_1317_, v___x_1319_, v___x_1325_);
v___x_1327_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_1328_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_1329_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1330_ = l_Lean_addMacroScope(v_quotContext_1304_, v___x_1329_, v_currMacroScope_1305_);
v___x_1331_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_1332_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1332_, 0, v___x_1308_);
lean_ctor_set(v___x_1332_, 1, v___x_1328_);
lean_ctor_set(v___x_1332_, 2, v___x_1330_);
lean_ctor_set(v___x_1332_, 3, v___x_1331_);
v___x_1333_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_1334_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1335_ = l_Lean_addMacroScope(v_quotContext_1304_, v___x_1334_, v_currMacroScope_1305_);
v___x_1336_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___closed__5));
v___x_1337_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1337_, 0, v___x_1308_);
lean_ctor_set(v___x_1337_, 1, v___x_1333_);
lean_ctor_set(v___x_1337_, 2, v___x_1335_);
lean_ctor_set(v___x_1337_, 3, v___x_1336_);
v___x_1338_ = l_Lean_Syntax_node1(v___x_1308_, v___x_1315_, v___x_1337_);
v___x_1339_ = l_Lean_Syntax_node2(v___x_1308_, v___x_1309_, v___x_1332_, v___x_1338_);
v___x_1340_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_1341_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1341_, 0, v___x_1308_);
lean_ctor_set(v___x_1341_, 1, v___x_1340_);
lean_inc(v___x_1339_);
v___x_1342_ = l_Lean_Syntax_node3(v___x_1308_, v___x_1327_, v___x_1339_, v___x_1341_, v___x_1339_);
v___x_1343_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_1344_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1344_, 0, v___x_1308_);
lean_ctor_set(v___x_1344_, 1, v___x_1343_);
v___x_1345_ = l_Lean_Syntax_node3(v___x_1308_, v___x_1316_, v___x_1326_, v___x_1342_, v___x_1344_);
v___x_1346_ = l_Lean_Syntax_node1(v___x_1308_, v___x_1315_, v___x_1345_);
v___x_1347_ = l_Lean_Syntax_node2(v___x_1308_, v___x_1309_, v___x_1314_, v___x_1346_);
v___x_1348_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1348_, 0, v___x_1347_);
lean_ctor_set(v___x_1348_, 1, v_a_1298_);
return v___x_1348_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1___boxed(lean_object* v_x_1349_, lean_object* v_a_1350_, lean_object* v_a_1351_){
_start:
{
lean_object* v_res_1352_; 
v_res_1352_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__4__1(v_x_1349_, v_a_1350_, v_a_1351_);
lean_dec_ref(v_a_1350_);
return v_res_1352_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__6(lean_object* v_x_1353_, lean_object* v_a_1354_, lean_object* v_a_1355_){
_start:
{
lean_object* v___x_1356_; uint8_t v___x_1357_; 
v___x_1356_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_1353_);
v___x_1357_ = l_Lean_Syntax_isOfKind(v_x_1353_, v___x_1356_);
if (v___x_1357_ == 0)
{
lean_object* v___x_1358_; lean_object* v___x_1359_; 
lean_dec(v_x_1353_);
v___x_1358_ = lean_box(0);
v___x_1359_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1359_, 0, v___x_1358_);
lean_ctor_set(v___x_1359_, 1, v_a_1355_);
return v___x_1359_;
}
else
{
lean_object* v___x_1360_; lean_object* v___x_1361_; lean_object* v___x_1362_; uint8_t v___x_1363_; 
v___x_1360_ = lean_unsigned_to_nat(0u);
v___x_1361_ = l_Lean_Syntax_getArg(v_x_1353_, v___x_1360_);
v___x_1362_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_1361_);
v___x_1363_ = l_Lean_Syntax_isOfKind(v___x_1361_, v___x_1362_);
if (v___x_1363_ == 0)
{
lean_object* v___x_1364_; lean_object* v___x_1365_; 
lean_dec(v___x_1361_);
lean_dec(v_x_1353_);
v___x_1364_ = lean_box(0);
v___x_1365_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1365_, 0, v___x_1364_);
lean_ctor_set(v___x_1365_, 1, v_a_1355_);
return v___x_1365_;
}
else
{
lean_object* v___x_1366_; lean_object* v___x_1367_; uint8_t v___x_1368_; 
v___x_1366_ = lean_unsigned_to_nat(1u);
v___x_1367_ = l_Lean_Syntax_getArg(v_x_1353_, v___x_1366_);
lean_dec(v_x_1353_);
lean_inc(v___x_1367_);
v___x_1368_ = l_Lean_Syntax_matchesNull(v___x_1367_, v___x_1366_);
if (v___x_1368_ == 0)
{
lean_object* v___x_1369_; lean_object* v___x_1370_; 
lean_dec(v___x_1367_);
lean_dec(v___x_1361_);
v___x_1369_ = lean_box(0);
v___x_1370_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1370_, 0, v___x_1369_);
lean_ctor_set(v___x_1370_, 1, v_a_1355_);
return v___x_1370_;
}
else
{
lean_object* v___x_1371_; lean_object* v___x_1372_; uint8_t v___x_1373_; 
v___x_1371_ = l_Lean_Syntax_getArg(v___x_1367_, v___x_1360_);
lean_dec(v___x_1367_);
v___x_1372_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_1371_);
v___x_1373_ = l_Lean_Syntax_isOfKind(v___x_1371_, v___x_1372_);
if (v___x_1373_ == 0)
{
lean_object* v___x_1374_; lean_object* v___x_1375_; 
lean_dec(v___x_1371_);
lean_dec(v___x_1361_);
v___x_1374_ = lean_box(0);
v___x_1375_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1375_, 0, v___x_1374_);
lean_ctor_set(v___x_1375_, 1, v_a_1355_);
return v___x_1375_;
}
else
{
lean_object* v___x_1376_; uint8_t v___x_1377_; 
v___x_1376_ = l_Lean_Syntax_getArg(v___x_1371_, v___x_1360_);
lean_inc(v___x_1376_);
v___x_1377_ = l_Lean_Syntax_isOfKind(v___x_1376_, v___x_1356_);
if (v___x_1377_ == 0)
{
lean_object* v___x_1378_; lean_object* v___x_1379_; 
lean_dec(v___x_1376_);
lean_dec(v___x_1371_);
lean_dec(v___x_1361_);
v___x_1378_ = lean_box(0);
v___x_1379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1379_, 0, v___x_1378_);
lean_ctor_set(v___x_1379_, 1, v_a_1355_);
return v___x_1379_;
}
else
{
lean_object* v___x_1380_; lean_object* v___x_1381_; uint8_t v___x_1382_; 
v___x_1380_ = l_Lean_Syntax_getArg(v___x_1376_, v___x_1360_);
v___x_1381_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1382_ = l_Lean_Syntax_matchesIdent(v___x_1380_, v___x_1381_);
lean_dec(v___x_1380_);
if (v___x_1382_ == 0)
{
lean_object* v___x_1383_; lean_object* v___x_1384_; 
lean_dec(v___x_1376_);
lean_dec(v___x_1371_);
lean_dec(v___x_1361_);
v___x_1383_ = lean_box(0);
v___x_1384_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1384_, 0, v___x_1383_);
lean_ctor_set(v___x_1384_, 1, v_a_1355_);
return v___x_1384_;
}
else
{
lean_object* v___x_1385_; uint8_t v___x_1386_; 
v___x_1385_ = l_Lean_Syntax_getArg(v___x_1376_, v___x_1366_);
lean_dec(v___x_1376_);
lean_inc(v___x_1385_);
v___x_1386_ = l_Lean_Syntax_matchesNull(v___x_1385_, v___x_1366_);
if (v___x_1386_ == 0)
{
lean_object* v___x_1387_; lean_object* v___x_1388_; 
lean_dec(v___x_1385_);
lean_dec(v___x_1371_);
lean_dec(v___x_1361_);
v___x_1387_ = lean_box(0);
v___x_1388_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1388_, 0, v___x_1387_);
lean_ctor_set(v___x_1388_, 1, v_a_1355_);
return v___x_1388_;
}
else
{
lean_object* v___x_1389_; lean_object* v___x_1390_; uint8_t v___x_1391_; 
v___x_1389_ = l_Lean_Syntax_getArg(v___x_1385_, v___x_1360_);
lean_dec(v___x_1385_);
v___x_1390_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1391_ = l_Lean_Syntax_matchesIdent(v___x_1389_, v___x_1390_);
lean_dec(v___x_1389_);
if (v___x_1391_ == 0)
{
lean_object* v___x_1392_; lean_object* v___x_1393_; 
lean_dec(v___x_1371_);
lean_dec(v___x_1361_);
v___x_1392_ = lean_box(0);
v___x_1393_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1393_, 0, v___x_1392_);
lean_ctor_set(v___x_1393_, 1, v_a_1355_);
return v___x_1393_;
}
else
{
lean_object* v___x_1394_; lean_object* v___x_1395_; uint8_t v___x_1396_; 
v___x_1394_ = lean_unsigned_to_nat(2u);
v___x_1395_ = l_Lean_Syntax_getArg(v___x_1371_, v___x_1394_);
lean_dec(v___x_1371_);
lean_inc(v___x_1395_);
v___x_1396_ = l_Lean_Syntax_isOfKind(v___x_1395_, v___x_1356_);
if (v___x_1396_ == 0)
{
lean_object* v___x_1397_; lean_object* v___x_1398_; 
lean_dec(v___x_1395_);
lean_dec(v___x_1361_);
v___x_1397_ = lean_box(0);
v___x_1398_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1398_, 0, v___x_1397_);
lean_ctor_set(v___x_1398_, 1, v_a_1355_);
return v___x_1398_;
}
else
{
lean_object* v___x_1399_; uint8_t v___x_1400_; 
v___x_1399_ = l_Lean_Syntax_getArg(v___x_1395_, v___x_1360_);
v___x_1400_ = l_Lean_Syntax_matchesIdent(v___x_1399_, v___x_1381_);
lean_dec(v___x_1399_);
if (v___x_1400_ == 0)
{
lean_object* v___x_1401_; lean_object* v___x_1402_; 
lean_dec(v___x_1395_);
lean_dec(v___x_1361_);
v___x_1401_ = lean_box(0);
v___x_1402_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1402_, 0, v___x_1401_);
lean_ctor_set(v___x_1402_, 1, v_a_1355_);
return v___x_1402_;
}
else
{
lean_object* v___x_1403_; uint8_t v___x_1404_; 
v___x_1403_ = l_Lean_Syntax_getArg(v___x_1395_, v___x_1366_);
lean_dec(v___x_1395_);
lean_inc(v___x_1403_);
v___x_1404_ = l_Lean_Syntax_matchesNull(v___x_1403_, v___x_1366_);
if (v___x_1404_ == 0)
{
lean_object* v___x_1405_; lean_object* v___x_1406_; 
lean_dec(v___x_1403_);
lean_dec(v___x_1361_);
v___x_1405_ = lean_box(0);
v___x_1406_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1406_, 0, v___x_1405_);
lean_ctor_set(v___x_1406_, 1, v_a_1355_);
return v___x_1406_;
}
else
{
lean_object* v___x_1407_; uint8_t v___x_1408_; 
v___x_1407_ = l_Lean_Syntax_getArg(v___x_1403_, v___x_1360_);
lean_dec(v___x_1403_);
v___x_1408_ = l_Lean_Syntax_matchesIdent(v___x_1407_, v___x_1390_);
lean_dec(v___x_1407_);
if (v___x_1408_ == 0)
{
lean_object* v___x_1409_; lean_object* v___x_1410_; 
lean_dec(v___x_1361_);
v___x_1409_ = lean_box(0);
v___x_1410_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1410_, 0, v___x_1409_);
lean_ctor_set(v___x_1410_, 1, v_a_1355_);
return v___x_1410_;
}
else
{
lean_object* v_ref_1411_; uint8_t v___x_1412_; lean_object* v___x_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; lean_object* v___x_1416_; lean_object* v___x_1417_; lean_object* v___x_1418_; 
v_ref_1411_ = l_Lean_replaceRef(v___x_1361_, v_a_1354_);
lean_dec(v___x_1361_);
v___x_1412_ = 0;
v___x_1413_ = l_Lean_SourceInfo_fromRef(v_ref_1411_, v___x_1412_);
lean_dec(v_ref_1411_);
v___x_1414_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__4___closed__1));
v___x_1415_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_1413_);
v___x_1416_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1416_, 0, v___x_1413_);
lean_ctor_set(v___x_1416_, 1, v___x_1415_);
v___x_1417_ = l_Lean_Syntax_node1(v___x_1413_, v___x_1414_, v___x_1416_);
v___x_1418_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1418_, 0, v___x_1417_);
lean_ctor_set(v___x_1418_, 1, v_a_1355_);
return v___x_1418_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__6___boxed(lean_object* v_x_1419_, lean_object* v_a_1420_, lean_object* v_a_1421_){
_start:
{
lean_object* v_res_1422_; 
v_res_1422_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__6(v_x_1419_, v_a_1420_, v_a_1421_);
lean_dec(v_a_1420_);
return v_res_1422_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__4__1(lean_object* v_x_1432_, lean_object* v_a_1433_, lean_object* v_a_1434_){
_start:
{
lean_object* v___x_1435_; uint8_t v___x_1436_; 
v___x_1435_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1));
v___x_1436_ = l_Lean_Syntax_isOfKind(v_x_1432_, v___x_1435_);
if (v___x_1436_ == 0)
{
lean_object* v___x_1437_; lean_object* v___x_1438_; 
v___x_1437_ = lean_box(1);
v___x_1438_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1438_, 0, v___x_1437_);
lean_ctor_set(v___x_1438_, 1, v_a_1434_);
return v___x_1438_;
}
else
{
lean_object* v_quotContext_1439_; lean_object* v_currMacroScope_1440_; lean_object* v_ref_1441_; uint8_t v___x_1442_; lean_object* v___x_1443_; lean_object* v___x_1444_; lean_object* v___x_1445_; lean_object* v___x_1446_; lean_object* v___x_1447_; lean_object* v___x_1448_; lean_object* v___x_1449_; 
v_quotContext_1439_ = lean_ctor_get(v_a_1433_, 1);
v_currMacroScope_1440_ = lean_ctor_get(v_a_1433_, 2);
v_ref_1441_ = lean_ctor_get(v_a_1433_, 5);
v___x_1442_ = 0;
v___x_1443_ = l_Lean_SourceInfo_fromRef(v_ref_1441_, v___x_1442_);
v___x_1444_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_1445_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_1440_);
lean_inc(v_quotContext_1439_);
v___x_1446_ = l_Lean_addMacroScope(v_quotContext_1439_, v___x_1445_, v_currMacroScope_1440_);
v___x_1447_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_1448_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1448_, 0, v___x_1443_);
lean_ctor_set(v___x_1448_, 1, v___x_1444_);
lean_ctor_set(v___x_1448_, 2, v___x_1446_);
lean_ctor_set(v___x_1448_, 3, v___x_1447_);
v___x_1449_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1449_, 0, v___x_1448_);
lean_ctor_set(v___x_1449_, 1, v_a_1434_);
return v___x_1449_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__4__1___boxed(lean_object* v_x_1450_, lean_object* v_a_1451_, lean_object* v_a_1452_){
_start:
{
lean_object* v_res_1453_; 
v_res_1453_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__4__1(v_x_1450_, v_a_1451_, v_a_1452_);
lean_dec_ref(v_a_1451_);
return v_res_1453_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__5(lean_object* v_x_1454_, lean_object* v_a_1455_, lean_object* v_a_1456_){
_start:
{
lean_object* v___x_1457_; uint8_t v___x_1458_; 
v___x_1457_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_1454_);
v___x_1458_ = l_Lean_Syntax_isOfKind(v_x_1454_, v___x_1457_);
if (v___x_1458_ == 0)
{
lean_object* v___x_1459_; lean_object* v___x_1460_; 
lean_dec(v_x_1454_);
v___x_1459_ = lean_box(0);
v___x_1460_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1460_, 0, v___x_1459_);
lean_ctor_set(v___x_1460_, 1, v_a_1456_);
return v___x_1460_;
}
else
{
lean_object* v_ref_1461_; uint8_t v___x_1462_; lean_object* v___x_1463_; lean_object* v___x_1464_; lean_object* v___x_1465_; lean_object* v___x_1466_; lean_object* v___x_1467_; lean_object* v___x_1468_; 
v_ref_1461_ = l_Lean_replaceRef(v_x_1454_, v_a_1455_);
lean_dec(v_x_1454_);
v___x_1462_ = 0;
v___x_1463_ = l_Lean_SourceInfo_fromRef(v_ref_1461_, v___x_1462_);
lean_dec(v_ref_1461_);
v___x_1464_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__4___closed__1));
v___x_1465_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_1463_);
v___x_1466_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1466_, 0, v___x_1463_);
lean_ctor_set(v___x_1466_, 1, v___x_1465_);
v___x_1467_ = l_Lean_Syntax_node1(v___x_1463_, v___x_1464_, v___x_1466_);
v___x_1468_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1468_, 0, v___x_1467_);
lean_ctor_set(v___x_1468_, 1, v_a_1456_);
return v___x_1468_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__5___boxed(lean_object* v_x_1469_, lean_object* v_a_1470_, lean_object* v_a_1471_){
_start:
{
lean_object* v_res_1472_; 
v_res_1472_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__5(v_x_1469_, v_a_1470_, v_a_1471_);
lean_dec(v_a_1470_);
return v_res_1472_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7(void){
_start:
{
lean_object* v___x_1491_; lean_object* v___x_1492_; 
v___x_1491_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__6));
v___x_1492_ = l_String_toRawSubstring_x27(v___x_1491_);
return v___x_1492_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15(void){
_start:
{
lean_object* v___x_1513_; lean_object* v___x_1514_; lean_object* v___x_1515_; 
v___x_1513_ = lean_unsigned_to_nat(3992646215u);
v___x_1514_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__14));
v___x_1515_ = l_Lean_Name_num___override(v___x_1514_, v___x_1513_);
return v___x_1515_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16(void){
_start:
{
lean_object* v___x_1516_; lean_object* v___x_1517_; lean_object* v___x_1518_; 
v___x_1516_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51));
v___x_1517_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__15);
v___x_1518_ = l_Lean_Name_str___override(v___x_1517_, v___x_1516_);
return v___x_1518_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17(void){
_start:
{
lean_object* v___x_1519_; lean_object* v___x_1520_; lean_object* v___x_1521_; 
v___x_1519_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53));
v___x_1520_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__16);
v___x_1521_ = l_Lean_Name_str___override(v___x_1520_, v___x_1519_);
return v___x_1521_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18(void){
_start:
{
lean_object* v___x_1522_; lean_object* v___x_1523_; lean_object* v___x_1524_; 
v___x_1522_ = lean_unsigned_to_nat(9u);
v___x_1523_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__17);
v___x_1524_ = l_Lean_Name_num___override(v___x_1523_, v___x_1522_);
return v___x_1524_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19(void){
_start:
{
lean_object* v___x_1525_; lean_object* v___x_1526_; lean_object* v___x_1527_; 
v___x_1525_ = lean_box(0);
v___x_1526_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__18);
v___x_1527_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1527_, 0, v___x_1526_);
lean_ctor_set(v___x_1527_, 1, v___x_1525_);
return v___x_1527_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20(void){
_start:
{
lean_object* v___x_1528_; lean_object* v___x_1529_; lean_object* v___x_1530_; 
v___x_1528_ = lean_box(0);
v___x_1529_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__19);
v___x_1530_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1530_, 0, v___x_1529_);
lean_ctor_set(v___x_1530_, 1, v___x_1528_);
return v___x_1530_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21(void){
_start:
{
lean_object* v___x_1531_; lean_object* v___x_1532_; lean_object* v___x_1533_; 
v___x_1531_ = lean_unsigned_to_nat(3992646215u);
v___x_1532_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__66));
v___x_1533_ = l_Lean_Name_num___override(v___x_1532_, v___x_1531_);
return v___x_1533_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22(void){
_start:
{
lean_object* v___x_1534_; lean_object* v___x_1535_; lean_object* v___x_1536_; 
v___x_1534_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__51));
v___x_1535_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__21);
v___x_1536_ = l_Lean_Name_str___override(v___x_1535_, v___x_1534_);
return v___x_1536_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23(void){
_start:
{
lean_object* v___x_1537_; lean_object* v___x_1538_; lean_object* v___x_1539_; 
v___x_1537_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__53));
v___x_1538_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__22);
v___x_1539_ = l_Lean_Name_str___override(v___x_1538_, v___x_1537_);
return v___x_1539_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24(void){
_start:
{
lean_object* v___x_1540_; lean_object* v___x_1541_; lean_object* v___x_1542_; 
v___x_1540_ = lean_unsigned_to_nat(10u);
v___x_1541_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__23);
v___x_1542_ = l_Lean_Name_num___override(v___x_1541_, v___x_1540_);
return v___x_1542_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25(void){
_start:
{
lean_object* v___x_1543_; lean_object* v___x_1544_; lean_object* v___x_1545_; 
v___x_1543_ = lean_box(0);
v___x_1544_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__24);
v___x_1545_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1545_, 0, v___x_1544_);
lean_ctor_set(v___x_1545_, 1, v___x_1543_);
return v___x_1545_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26(void){
_start:
{
lean_object* v___x_1546_; lean_object* v___x_1547_; lean_object* v___x_1548_; 
v___x_1546_ = lean_box(0);
v___x_1547_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__25);
v___x_1548_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1548_, 0, v___x_1547_);
lean_ctor_set(v___x_1548_, 1, v___x_1546_);
return v___x_1548_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1(lean_object* v_x_1549_, lean_object* v_a_1550_, lean_object* v_a_1551_){
_start:
{
lean_object* v___x_1552_; lean_object* v___x_1553_; uint8_t v___x_1554_; 
v___x_1552_ = lean_box(0);
v___x_1553_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1));
v___x_1554_ = l_Lean_Syntax_isOfKind(v_x_1549_, v___x_1553_);
if (v___x_1554_ == 0)
{
lean_object* v___x_1555_; lean_object* v___x_1556_; 
v___x_1555_ = lean_box(1);
v___x_1556_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1556_, 0, v___x_1555_);
lean_ctor_set(v___x_1556_, 1, v_a_1551_);
return v___x_1556_;
}
else
{
lean_object* v_quotContext_1557_; lean_object* v_currMacroScope_1558_; lean_object* v_ref_1559_; uint8_t v___x_1560_; lean_object* v___x_1561_; lean_object* v___x_1562_; lean_object* v___x_1563_; lean_object* v___x_1564_; lean_object* v___x_1565_; lean_object* v___x_1566_; lean_object* v___x_1567_; lean_object* v___x_1568_; lean_object* v___x_1569_; lean_object* v___x_1570_; lean_object* v___x_1571_; lean_object* v___x_1572_; lean_object* v___x_1573_; lean_object* v___x_1574_; lean_object* v___x_1575_; lean_object* v___x_1576_; lean_object* v___x_1577_; lean_object* v___x_1578_; lean_object* v___x_1579_; lean_object* v___x_1580_; lean_object* v___x_1581_; lean_object* v___x_1582_; lean_object* v___x_1583_; lean_object* v___x_1584_; lean_object* v___x_1585_; lean_object* v___x_1586_; lean_object* v___x_1587_; lean_object* v___x_1588_; lean_object* v___x_1589_; lean_object* v___x_1590_; lean_object* v___x_1591_; lean_object* v___x_1592_; lean_object* v___x_1593_; lean_object* v___x_1594_; lean_object* v___x_1595_; lean_object* v___x_1596_; lean_object* v___x_1597_; lean_object* v___x_1598_; lean_object* v___x_1599_; lean_object* v___x_1600_; lean_object* v___x_1601_; lean_object* v___x_1602_; lean_object* v___x_1603_; lean_object* v___x_1604_; lean_object* v___x_1605_; lean_object* v___x_1606_; lean_object* v___x_1607_; lean_object* v___x_1608_; lean_object* v___x_1609_; lean_object* v___x_1610_; lean_object* v___x_1611_; 
v_quotContext_1557_ = lean_ctor_get(v_a_1550_, 1);
v_currMacroScope_1558_ = lean_ctor_get(v_a_1550_, 2);
v_ref_1559_ = lean_ctor_get(v_a_1550_, 5);
v___x_1560_ = 0;
v___x_1561_ = l_Lean_SourceInfo_fromRef(v_ref_1559_, v___x_1560_);
v___x_1562_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_1563_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_1564_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_1558_, 5);
lean_inc_n(v_quotContext_1557_, 5);
v___x_1565_ = l_Lean_addMacroScope(v_quotContext_1557_, v___x_1564_, v_currMacroScope_1558_);
v___x_1566_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_1561_, 18);
v___x_1567_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1567_, 0, v___x_1561_);
lean_ctor_set(v___x_1567_, 1, v___x_1563_);
lean_ctor_set(v___x_1567_, 2, v___x_1565_);
lean_ctor_set(v___x_1567_, 3, v___x_1566_);
v___x_1568_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_1569_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_1570_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_1571_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_1572_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1572_, 0, v___x_1561_);
lean_ctor_set(v___x_1572_, 1, v___x_1571_);
v___x_1573_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_1574_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_1575_ = l_Lean_addMacroScope(v_quotContext_1557_, v___x_1552_, v_currMacroScope_1558_);
v___x_1576_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_1577_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1577_, 0, v___x_1561_);
lean_ctor_set(v___x_1577_, 1, v___x_1574_);
lean_ctor_set(v___x_1577_, 2, v___x_1575_);
lean_ctor_set(v___x_1577_, 3, v___x_1576_);
v___x_1578_ = l_Lean_Syntax_node1(v___x_1561_, v___x_1573_, v___x_1577_);
v___x_1579_ = l_Lean_Syntax_node2(v___x_1561_, v___x_1570_, v___x_1572_, v___x_1578_);
v___x_1580_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__35);
v___x_1581_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36));
v___x_1582_ = l_Lean_addMacroScope(v_quotContext_1557_, v___x_1581_, v_currMacroScope_1558_);
v___x_1583_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__39));
v___x_1584_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1584_, 0, v___x_1561_);
lean_ctor_set(v___x_1584_, 1, v___x_1580_);
lean_ctor_set(v___x_1584_, 2, v___x_1582_);
lean_ctor_set(v___x_1584_, 3, v___x_1583_);
v___x_1585_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__1));
v___x_1586_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__3));
v___x_1587_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__4));
v___x_1588_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1588_, 0, v___x_1561_);
lean_ctor_set(v___x_1588_, 1, v___x_1587_);
v___x_1589_ = l_Lean_Syntax_node1(v___x_1561_, v___x_1586_, v___x_1588_);
v___x_1590_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__5));
v___x_1591_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1591_, 0, v___x_1561_);
lean_ctor_set(v___x_1591_, 1, v___x_1590_);
v___x_1592_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__7);
v___x_1593_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__8));
v___x_1594_ = l_Lean_addMacroScope(v_quotContext_1557_, v___x_1593_, v_currMacroScope_1558_);
v___x_1595_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__20);
v___x_1596_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1596_, 0, v___x_1561_);
lean_ctor_set(v___x_1596_, 1, v___x_1592_);
lean_ctor_set(v___x_1596_, 2, v___x_1594_);
lean_ctor_set(v___x_1596_, 3, v___x_1595_);
v___x_1597_ = l_Lean_Syntax_node3(v___x_1561_, v___x_1585_, v___x_1589_, v___x_1591_, v___x_1596_);
v___x_1598_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_1599_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1599_, 0, v___x_1561_);
lean_ctor_set(v___x_1599_, 1, v___x_1598_);
lean_inc_ref(v___x_1599_);
lean_inc(v___x_1579_);
v___x_1600_ = l_Lean_Syntax_node3(v___x_1561_, v___x_1569_, v___x_1579_, v___x_1597_, v___x_1599_);
v___x_1601_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_1602_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1603_ = l_Lean_addMacroScope(v_quotContext_1557_, v___x_1602_, v_currMacroScope_1558_);
v___x_1604_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26);
v___x_1605_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1605_, 0, v___x_1561_);
lean_ctor_set(v___x_1605_, 1, v___x_1601_);
lean_ctor_set(v___x_1605_, 2, v___x_1603_);
lean_ctor_set(v___x_1605_, 3, v___x_1604_);
v___x_1606_ = l_Lean_Syntax_node2(v___x_1561_, v___x_1568_, v___x_1600_, v___x_1605_);
v___x_1607_ = l_Lean_Syntax_node2(v___x_1561_, v___x_1562_, v___x_1584_, v___x_1606_);
v___x_1608_ = l_Lean_Syntax_node3(v___x_1561_, v___x_1569_, v___x_1579_, v___x_1607_, v___x_1599_);
v___x_1609_ = l_Lean_Syntax_node1(v___x_1561_, v___x_1568_, v___x_1608_);
v___x_1610_ = l_Lean_Syntax_node2(v___x_1561_, v___x_1562_, v___x_1567_, v___x_1609_);
v___x_1611_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1611_, 0, v___x_1610_);
lean_ctor_set(v___x_1611_, 1, v_a_1551_);
return v___x_1611_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___boxed(lean_object* v_x_1612_, lean_object* v_a_1613_, lean_object* v_a_1614_){
_start:
{
lean_object* v_res_1615_; 
v_res_1615_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1(v_x_1612_, v_a_1613_, v_a_1614_);
lean_dec_ref(v_a_1613_);
return v_res_1615_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__7(lean_object* v_x_1616_, lean_object* v_a_1617_, lean_object* v_a_1618_){
_start:
{
lean_object* v___x_1619_; uint8_t v___x_1620_; 
v___x_1619_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_1616_);
v___x_1620_ = l_Lean_Syntax_isOfKind(v_x_1616_, v___x_1619_);
if (v___x_1620_ == 0)
{
lean_object* v___x_1621_; lean_object* v___x_1622_; 
lean_dec(v_x_1616_);
v___x_1621_ = lean_box(0);
v___x_1622_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1622_, 0, v___x_1621_);
lean_ctor_set(v___x_1622_, 1, v_a_1618_);
return v___x_1622_;
}
else
{
lean_object* v___x_1623_; lean_object* v___x_1624_; lean_object* v___x_1625_; uint8_t v___x_1626_; 
v___x_1623_ = lean_unsigned_to_nat(0u);
v___x_1624_ = l_Lean_Syntax_getArg(v_x_1616_, v___x_1623_);
v___x_1625_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_1624_);
v___x_1626_ = l_Lean_Syntax_isOfKind(v___x_1624_, v___x_1625_);
if (v___x_1626_ == 0)
{
lean_object* v___x_1627_; lean_object* v___x_1628_; 
lean_dec(v___x_1624_);
lean_dec(v_x_1616_);
v___x_1627_ = lean_box(0);
v___x_1628_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1628_, 0, v___x_1627_);
lean_ctor_set(v___x_1628_, 1, v_a_1618_);
return v___x_1628_;
}
else
{
lean_object* v___x_1629_; lean_object* v___x_1630_; uint8_t v___x_1631_; 
v___x_1629_ = lean_unsigned_to_nat(1u);
v___x_1630_ = l_Lean_Syntax_getArg(v_x_1616_, v___x_1629_);
lean_dec(v_x_1616_);
lean_inc(v___x_1630_);
v___x_1631_ = l_Lean_Syntax_matchesNull(v___x_1630_, v___x_1629_);
if (v___x_1631_ == 0)
{
lean_object* v___x_1632_; lean_object* v___x_1633_; 
lean_dec(v___x_1630_);
lean_dec(v___x_1624_);
v___x_1632_ = lean_box(0);
v___x_1633_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1633_, 0, v___x_1632_);
lean_ctor_set(v___x_1633_, 1, v_a_1618_);
return v___x_1633_;
}
else
{
lean_object* v___x_1634_; uint8_t v___x_1635_; 
v___x_1634_ = l_Lean_Syntax_getArg(v___x_1630_, v___x_1623_);
lean_dec(v___x_1630_);
lean_inc(v___x_1634_);
v___x_1635_ = l_Lean_Syntax_isOfKind(v___x_1634_, v___x_1619_);
if (v___x_1635_ == 0)
{
lean_object* v___x_1636_; lean_object* v___x_1637_; 
lean_dec(v___x_1634_);
lean_dec(v___x_1624_);
v___x_1636_ = lean_box(0);
v___x_1637_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1637_, 0, v___x_1636_);
lean_ctor_set(v___x_1637_, 1, v_a_1618_);
return v___x_1637_;
}
else
{
lean_object* v___x_1638_; lean_object* v___x_1639_; uint8_t v___x_1640_; 
v___x_1638_ = l_Lean_Syntax_getArg(v___x_1634_, v___x_1623_);
v___x_1639_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__36));
v___x_1640_ = l_Lean_Syntax_matchesIdent(v___x_1638_, v___x_1639_);
lean_dec(v___x_1638_);
if (v___x_1640_ == 0)
{
lean_object* v___x_1641_; lean_object* v___x_1642_; 
lean_dec(v___x_1634_);
lean_dec(v___x_1624_);
v___x_1641_ = lean_box(0);
v___x_1642_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1642_, 0, v___x_1641_);
lean_ctor_set(v___x_1642_, 1, v_a_1618_);
return v___x_1642_;
}
else
{
lean_object* v___x_1643_; lean_object* v___x_1644_; uint8_t v___x_1645_; 
v___x_1643_ = l_Lean_Syntax_getArg(v___x_1634_, v___x_1629_);
lean_dec(v___x_1634_);
v___x_1644_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_1643_);
v___x_1645_ = l_Lean_Syntax_matchesNull(v___x_1643_, v___x_1644_);
if (v___x_1645_ == 0)
{
lean_object* v___x_1646_; lean_object* v___x_1647_; 
lean_dec(v___x_1643_);
lean_dec(v___x_1624_);
v___x_1646_ = lean_box(0);
v___x_1647_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1647_, 0, v___x_1646_);
lean_ctor_set(v___x_1647_, 1, v_a_1618_);
return v___x_1647_;
}
else
{
lean_object* v___x_1648_; lean_object* v___x_1649_; uint8_t v___x_1650_; 
v___x_1648_ = l_Lean_Syntax_getArg(v___x_1643_, v___x_1623_);
v___x_1649_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__1));
lean_inc(v___x_1648_);
v___x_1650_ = l_Lean_Syntax_isOfKind(v___x_1648_, v___x_1649_);
if (v___x_1650_ == 0)
{
lean_object* v___x_1651_; lean_object* v___x_1652_; 
lean_dec(v___x_1648_);
lean_dec(v___x_1643_);
lean_dec(v___x_1624_);
v___x_1651_ = lean_box(0);
v___x_1652_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1652_, 0, v___x_1651_);
lean_ctor_set(v___x_1652_, 1, v_a_1618_);
return v___x_1652_;
}
else
{
lean_object* v___x_1653_; lean_object* v___x_1654_; lean_object* v___x_1655_; uint8_t v___x_1656_; 
v___x_1653_ = l_Lean_Syntax_getArg(v___x_1648_, v___x_1623_);
v___x_1654_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__3));
v___x_1655_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__4));
v___x_1656_ = l_Lean_Syntax_matchesLit(v___x_1653_, v___x_1654_, v___x_1655_);
lean_dec(v___x_1653_);
if (v___x_1656_ == 0)
{
lean_object* v___x_1657_; lean_object* v___x_1658_; 
lean_dec(v___x_1648_);
lean_dec(v___x_1643_);
lean_dec(v___x_1624_);
v___x_1657_ = lean_box(0);
v___x_1658_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1658_, 0, v___x_1657_);
lean_ctor_set(v___x_1658_, 1, v_a_1618_);
return v___x_1658_;
}
else
{
lean_object* v___x_1659_; lean_object* v___x_1660_; uint8_t v___x_1661_; 
v___x_1659_ = l_Lean_Syntax_getArg(v___x_1648_, v___x_1644_);
lean_dec(v___x_1648_);
v___x_1660_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__8));
v___x_1661_ = l_Lean_Syntax_matchesIdent(v___x_1659_, v___x_1660_);
lean_dec(v___x_1659_);
if (v___x_1661_ == 0)
{
lean_object* v___x_1662_; lean_object* v___x_1663_; 
lean_dec(v___x_1643_);
lean_dec(v___x_1624_);
v___x_1662_ = lean_box(0);
v___x_1663_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1663_, 0, v___x_1662_);
lean_ctor_set(v___x_1663_, 1, v_a_1618_);
return v___x_1663_;
}
else
{
lean_object* v___x_1664_; lean_object* v___x_1665_; uint8_t v___x_1666_; 
v___x_1664_ = l_Lean_Syntax_getArg(v___x_1643_, v___x_1629_);
lean_dec(v___x_1643_);
v___x_1665_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1666_ = l_Lean_Syntax_matchesIdent(v___x_1664_, v___x_1665_);
lean_dec(v___x_1664_);
if (v___x_1666_ == 0)
{
lean_object* v___x_1667_; lean_object* v___x_1668_; 
lean_dec(v___x_1624_);
v___x_1667_ = lean_box(0);
v___x_1668_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1668_, 0, v___x_1667_);
lean_ctor_set(v___x_1668_, 1, v_a_1618_);
return v___x_1668_;
}
else
{
lean_object* v_ref_1669_; uint8_t v___x_1670_; lean_object* v___x_1671_; lean_object* v___x_1672_; lean_object* v___x_1673_; lean_object* v___x_1674_; lean_object* v___x_1675_; lean_object* v___x_1676_; 
v_ref_1669_ = l_Lean_replaceRef(v___x_1624_, v_a_1617_);
lean_dec(v___x_1624_);
v___x_1670_ = 0;
v___x_1671_ = l_Lean_SourceInfo_fromRef(v_ref_1669_, v___x_1670_);
lean_dec(v_ref_1669_);
v___x_1672_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI__1___closed__1));
v___x_1673_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03bdI___closed__15));
lean_inc(v___x_1671_);
v___x_1674_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1674_, 0, v___x_1671_);
lean_ctor_set(v___x_1674_, 1, v___x_1673_);
v___x_1675_ = l_Lean_Syntax_node1(v___x_1671_, v___x_1672_, v___x_1674_);
v___x_1676_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1676_, 0, v___x_1675_);
lean_ctor_set(v___x_1676_, 1, v_a_1618_);
return v___x_1676_;
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__7___boxed(lean_object* v_x_1677_, lean_object* v_a_1678_, lean_object* v_a_1679_){
_start:
{
lean_object* v_res_1680_; 
v_res_1680_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__7(v_x_1677_, v_a_1678_, v_a_1679_);
lean_dec(v_a_1678_);
return v_res_1680_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__5__1(lean_object* v_x_1690_, lean_object* v_a_1691_, lean_object* v_a_1692_){
_start:
{
lean_object* v___x_1693_; lean_object* v___x_1694_; uint8_t v___x_1695_; 
v___x_1693_ = lean_box(0);
v___x_1694_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1));
v___x_1695_ = l_Lean_Syntax_isOfKind(v_x_1690_, v___x_1694_);
if (v___x_1695_ == 0)
{
lean_object* v___x_1696_; lean_object* v___x_1697_; 
v___x_1696_ = lean_box(1);
v___x_1697_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1697_, 0, v___x_1696_);
lean_ctor_set(v___x_1697_, 1, v_a_1692_);
return v___x_1697_;
}
else
{
lean_object* v_quotContext_1698_; lean_object* v_currMacroScope_1699_; lean_object* v_ref_1700_; uint8_t v___x_1701_; lean_object* v___x_1702_; lean_object* v___x_1703_; lean_object* v___x_1704_; lean_object* v___x_1705_; lean_object* v___x_1706_; lean_object* v___x_1707_; lean_object* v___x_1708_; lean_object* v___x_1709_; lean_object* v___x_1710_; lean_object* v___x_1711_; lean_object* v___x_1712_; lean_object* v___x_1713_; lean_object* v___x_1714_; lean_object* v___x_1715_; lean_object* v___x_1716_; lean_object* v___x_1717_; lean_object* v___x_1718_; lean_object* v___x_1719_; lean_object* v___x_1720_; lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; lean_object* v___x_1724_; lean_object* v___x_1725_; lean_object* v___x_1726_; lean_object* v___x_1727_; lean_object* v___x_1728_; lean_object* v___x_1729_; lean_object* v___x_1730_; lean_object* v___x_1731_; lean_object* v___x_1732_; lean_object* v___x_1733_; lean_object* v___x_1734_; lean_object* v___x_1735_; lean_object* v___x_1736_; lean_object* v___x_1737_; lean_object* v___x_1738_; lean_object* v___x_1739_; lean_object* v___x_1740_; lean_object* v___x_1741_; lean_object* v___x_1742_; 
v_quotContext_1698_ = lean_ctor_get(v_a_1691_, 1);
v_currMacroScope_1699_ = lean_ctor_get(v_a_1691_, 2);
v_ref_1700_ = lean_ctor_get(v_a_1691_, 5);
v___x_1701_ = 0;
v___x_1702_ = l_Lean_SourceInfo_fromRef(v_ref_1700_, v___x_1701_);
v___x_1703_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_1704_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_1705_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_1699_, 4);
lean_inc_n(v_quotContext_1698_, 4);
v___x_1706_ = l_Lean_addMacroScope(v_quotContext_1698_, v___x_1705_, v_currMacroScope_1699_);
v___x_1707_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_1702_, 14);
v___x_1708_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1708_, 0, v___x_1702_);
lean_ctor_set(v___x_1708_, 1, v___x_1704_);
lean_ctor_set(v___x_1708_, 2, v___x_1706_);
lean_ctor_set(v___x_1708_, 3, v___x_1707_);
v___x_1709_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_1710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_1711_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_1712_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_1713_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1713_, 0, v___x_1702_);
lean_ctor_set(v___x_1713_, 1, v___x_1712_);
v___x_1714_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_1715_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_1716_ = l_Lean_addMacroScope(v_quotContext_1698_, v___x_1693_, v_currMacroScope_1699_);
v___x_1717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_1718_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1718_, 0, v___x_1702_);
lean_ctor_set(v___x_1718_, 1, v___x_1715_);
lean_ctor_set(v___x_1718_, 2, v___x_1716_);
lean_ctor_set(v___x_1718_, 3, v___x_1717_);
v___x_1719_ = l_Lean_Syntax_node1(v___x_1702_, v___x_1714_, v___x_1718_);
v___x_1720_ = l_Lean_Syntax_node2(v___x_1702_, v___x_1711_, v___x_1713_, v___x_1719_);
v___x_1721_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_1722_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_1723_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1724_ = l_Lean_addMacroScope(v_quotContext_1698_, v___x_1723_, v_currMacroScope_1699_);
v___x_1725_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_1726_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1726_, 0, v___x_1702_);
lean_ctor_set(v___x_1726_, 1, v___x_1722_);
lean_ctor_set(v___x_1726_, 2, v___x_1724_);
lean_ctor_set(v___x_1726_, 3, v___x_1725_);
v___x_1727_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_1728_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1729_ = l_Lean_addMacroScope(v_quotContext_1698_, v___x_1728_, v_currMacroScope_1699_);
v___x_1730_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1__1___closed__26);
v___x_1731_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1731_, 0, v___x_1702_);
lean_ctor_set(v___x_1731_, 1, v___x_1727_);
lean_ctor_set(v___x_1731_, 2, v___x_1729_);
lean_ctor_set(v___x_1731_, 3, v___x_1730_);
v___x_1732_ = l_Lean_Syntax_node1(v___x_1702_, v___x_1709_, v___x_1731_);
v___x_1733_ = l_Lean_Syntax_node2(v___x_1702_, v___x_1703_, v___x_1726_, v___x_1732_);
v___x_1734_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_1735_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1735_, 0, v___x_1702_);
lean_ctor_set(v___x_1735_, 1, v___x_1734_);
lean_inc(v___x_1733_);
v___x_1736_ = l_Lean_Syntax_node3(v___x_1702_, v___x_1721_, v___x_1733_, v___x_1735_, v___x_1733_);
v___x_1737_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_1738_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1738_, 0, v___x_1702_);
lean_ctor_set(v___x_1738_, 1, v___x_1737_);
v___x_1739_ = l_Lean_Syntax_node3(v___x_1702_, v___x_1710_, v___x_1720_, v___x_1736_, v___x_1738_);
v___x_1740_ = l_Lean_Syntax_node1(v___x_1702_, v___x_1709_, v___x_1739_);
v___x_1741_ = l_Lean_Syntax_node2(v___x_1702_, v___x_1703_, v___x_1708_, v___x_1740_);
v___x_1742_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1741_);
lean_ctor_set(v___x_1742_, 1, v_a_1692_);
return v___x_1742_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__5__1___boxed(lean_object* v_x_1743_, lean_object* v_a_1744_, lean_object* v_a_1745_){
_start:
{
lean_object* v_res_1746_; 
v_res_1746_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__5__1(v_x_1743_, v_a_1744_, v_a_1745_);
lean_dec_ref(v_a_1744_);
return v_res_1746_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__8(lean_object* v_x_1747_, lean_object* v_a_1748_, lean_object* v_a_1749_){
_start:
{
lean_object* v___x_1750_; uint8_t v___x_1751_; 
v___x_1750_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_1747_);
v___x_1751_ = l_Lean_Syntax_isOfKind(v_x_1747_, v___x_1750_);
if (v___x_1751_ == 0)
{
lean_object* v___x_1752_; lean_object* v___x_1753_; 
lean_dec(v_x_1747_);
v___x_1752_ = lean_box(0);
v___x_1753_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1753_, 0, v___x_1752_);
lean_ctor_set(v___x_1753_, 1, v_a_1749_);
return v___x_1753_;
}
else
{
lean_object* v___x_1754_; lean_object* v___x_1755_; lean_object* v___x_1756_; uint8_t v___x_1757_; 
v___x_1754_ = lean_unsigned_to_nat(0u);
v___x_1755_ = l_Lean_Syntax_getArg(v_x_1747_, v___x_1754_);
v___x_1756_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_1755_);
v___x_1757_ = l_Lean_Syntax_isOfKind(v___x_1755_, v___x_1756_);
if (v___x_1757_ == 0)
{
lean_object* v___x_1758_; lean_object* v___x_1759_; 
lean_dec(v___x_1755_);
lean_dec(v_x_1747_);
v___x_1758_ = lean_box(0);
v___x_1759_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1759_, 0, v___x_1758_);
lean_ctor_set(v___x_1759_, 1, v_a_1749_);
return v___x_1759_;
}
else
{
lean_object* v___x_1760_; lean_object* v___x_1761_; uint8_t v___x_1762_; 
v___x_1760_ = lean_unsigned_to_nat(1u);
v___x_1761_ = l_Lean_Syntax_getArg(v_x_1747_, v___x_1760_);
lean_dec(v_x_1747_);
lean_inc(v___x_1761_);
v___x_1762_ = l_Lean_Syntax_matchesNull(v___x_1761_, v___x_1760_);
if (v___x_1762_ == 0)
{
lean_object* v___x_1763_; lean_object* v___x_1764_; 
lean_dec(v___x_1761_);
lean_dec(v___x_1755_);
v___x_1763_ = lean_box(0);
v___x_1764_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1764_, 0, v___x_1763_);
lean_ctor_set(v___x_1764_, 1, v_a_1749_);
return v___x_1764_;
}
else
{
lean_object* v___x_1765_; lean_object* v___x_1766_; uint8_t v___x_1767_; 
v___x_1765_ = l_Lean_Syntax_getArg(v___x_1761_, v___x_1754_);
lean_dec(v___x_1761_);
v___x_1766_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_1765_);
v___x_1767_ = l_Lean_Syntax_isOfKind(v___x_1765_, v___x_1766_);
if (v___x_1767_ == 0)
{
lean_object* v___x_1768_; lean_object* v___x_1769_; 
lean_dec(v___x_1765_);
lean_dec(v___x_1755_);
v___x_1768_ = lean_box(0);
v___x_1769_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1769_, 0, v___x_1768_);
lean_ctor_set(v___x_1769_, 1, v_a_1749_);
return v___x_1769_;
}
else
{
lean_object* v___x_1770_; uint8_t v___x_1771_; 
v___x_1770_ = l_Lean_Syntax_getArg(v___x_1765_, v___x_1754_);
lean_inc(v___x_1770_);
v___x_1771_ = l_Lean_Syntax_isOfKind(v___x_1770_, v___x_1750_);
if (v___x_1771_ == 0)
{
lean_object* v___x_1772_; lean_object* v___x_1773_; 
lean_dec(v___x_1770_);
lean_dec(v___x_1765_);
lean_dec(v___x_1755_);
v___x_1772_ = lean_box(0);
v___x_1773_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1773_, 0, v___x_1772_);
lean_ctor_set(v___x_1773_, 1, v_a_1749_);
return v___x_1773_;
}
else
{
lean_object* v___x_1774_; lean_object* v___x_1775_; uint8_t v___x_1776_; 
v___x_1774_ = l_Lean_Syntax_getArg(v___x_1770_, v___x_1754_);
v___x_1775_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1776_ = l_Lean_Syntax_matchesIdent(v___x_1774_, v___x_1775_);
lean_dec(v___x_1774_);
if (v___x_1776_ == 0)
{
lean_object* v___x_1777_; lean_object* v___x_1778_; 
lean_dec(v___x_1770_);
lean_dec(v___x_1765_);
lean_dec(v___x_1755_);
v___x_1777_ = lean_box(0);
v___x_1778_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1778_, 0, v___x_1777_);
lean_ctor_set(v___x_1778_, 1, v_a_1749_);
return v___x_1778_;
}
else
{
lean_object* v___x_1779_; uint8_t v___x_1780_; 
v___x_1779_ = l_Lean_Syntax_getArg(v___x_1770_, v___x_1760_);
lean_dec(v___x_1770_);
lean_inc(v___x_1779_);
v___x_1780_ = l_Lean_Syntax_matchesNull(v___x_1779_, v___x_1760_);
if (v___x_1780_ == 0)
{
lean_object* v___x_1781_; lean_object* v___x_1782_; 
lean_dec(v___x_1779_);
lean_dec(v___x_1765_);
lean_dec(v___x_1755_);
v___x_1781_ = lean_box(0);
v___x_1782_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1782_, 0, v___x_1781_);
lean_ctor_set(v___x_1782_, 1, v_a_1749_);
return v___x_1782_;
}
else
{
lean_object* v___x_1783_; lean_object* v___x_1784_; uint8_t v___x_1785_; 
v___x_1783_ = l_Lean_Syntax_getArg(v___x_1779_, v___x_1754_);
lean_dec(v___x_1779_);
v___x_1784_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1785_ = l_Lean_Syntax_matchesIdent(v___x_1783_, v___x_1784_);
lean_dec(v___x_1783_);
if (v___x_1785_ == 0)
{
lean_object* v___x_1786_; lean_object* v___x_1787_; 
lean_dec(v___x_1765_);
lean_dec(v___x_1755_);
v___x_1786_ = lean_box(0);
v___x_1787_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1787_, 0, v___x_1786_);
lean_ctor_set(v___x_1787_, 1, v_a_1749_);
return v___x_1787_;
}
else
{
lean_object* v___x_1788_; lean_object* v___x_1789_; uint8_t v___x_1790_; 
v___x_1788_ = lean_unsigned_to_nat(2u);
v___x_1789_ = l_Lean_Syntax_getArg(v___x_1765_, v___x_1788_);
lean_dec(v___x_1765_);
lean_inc(v___x_1789_);
v___x_1790_ = l_Lean_Syntax_isOfKind(v___x_1789_, v___x_1750_);
if (v___x_1790_ == 0)
{
lean_object* v___x_1791_; lean_object* v___x_1792_; 
lean_dec(v___x_1789_);
lean_dec(v___x_1755_);
v___x_1791_ = lean_box(0);
v___x_1792_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1792_, 0, v___x_1791_);
lean_ctor_set(v___x_1792_, 1, v_a_1749_);
return v___x_1792_;
}
else
{
lean_object* v___x_1793_; uint8_t v___x_1794_; 
v___x_1793_ = l_Lean_Syntax_getArg(v___x_1789_, v___x_1754_);
v___x_1794_ = l_Lean_Syntax_matchesIdent(v___x_1793_, v___x_1775_);
lean_dec(v___x_1793_);
if (v___x_1794_ == 0)
{
lean_object* v___x_1795_; lean_object* v___x_1796_; 
lean_dec(v___x_1789_);
lean_dec(v___x_1755_);
v___x_1795_ = lean_box(0);
v___x_1796_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1796_, 0, v___x_1795_);
lean_ctor_set(v___x_1796_, 1, v_a_1749_);
return v___x_1796_;
}
else
{
lean_object* v___x_1797_; uint8_t v___x_1798_; 
v___x_1797_ = l_Lean_Syntax_getArg(v___x_1789_, v___x_1760_);
lean_dec(v___x_1789_);
lean_inc(v___x_1797_);
v___x_1798_ = l_Lean_Syntax_matchesNull(v___x_1797_, v___x_1760_);
if (v___x_1798_ == 0)
{
lean_object* v___x_1799_; lean_object* v___x_1800_; 
lean_dec(v___x_1797_);
lean_dec(v___x_1755_);
v___x_1799_ = lean_box(0);
v___x_1800_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1800_, 0, v___x_1799_);
lean_ctor_set(v___x_1800_, 1, v_a_1749_);
return v___x_1800_;
}
else
{
lean_object* v___x_1801_; uint8_t v___x_1802_; 
v___x_1801_ = l_Lean_Syntax_getArg(v___x_1797_, v___x_1754_);
lean_dec(v___x_1797_);
v___x_1802_ = l_Lean_Syntax_matchesIdent(v___x_1801_, v___x_1784_);
lean_dec(v___x_1801_);
if (v___x_1802_ == 0)
{
lean_object* v___x_1803_; lean_object* v___x_1804_; 
lean_dec(v___x_1755_);
v___x_1803_ = lean_box(0);
v___x_1804_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1804_, 0, v___x_1803_);
lean_ctor_set(v___x_1804_, 1, v_a_1749_);
return v___x_1804_;
}
else
{
lean_object* v_ref_1805_; uint8_t v___x_1806_; lean_object* v___x_1807_; lean_object* v___x_1808_; lean_object* v___x_1809_; lean_object* v___x_1810_; lean_object* v___x_1811_; lean_object* v___x_1812_; 
v_ref_1805_ = l_Lean_replaceRef(v___x_1755_, v_a_1748_);
lean_dec(v___x_1755_);
v___x_1806_ = 0;
v___x_1807_ = l_Lean_SourceInfo_fromRef(v_ref_1805_, v___x_1806_);
lean_dec(v_ref_1805_);
v___x_1808_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__5___closed__1));
v___x_1809_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_1807_);
v___x_1810_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1810_, 0, v___x_1807_);
lean_ctor_set(v___x_1810_, 1, v___x_1809_);
v___x_1811_ = l_Lean_Syntax_node1(v___x_1807_, v___x_1808_, v___x_1810_);
v___x_1812_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1812_, 0, v___x_1811_);
lean_ctor_set(v___x_1812_, 1, v_a_1749_);
return v___x_1812_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__8___boxed(lean_object* v_x_1813_, lean_object* v_a_1814_, lean_object* v_a_1815_){
_start:
{
lean_object* v_res_1816_; 
v_res_1816_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__8(v_x_1813_, v_a_1814_, v_a_1815_);
lean_dec(v_a_1814_);
return v_res_1816_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__5__1(lean_object* v_x_1826_, lean_object* v_a_1827_, lean_object* v_a_1828_){
_start:
{
lean_object* v___x_1829_; uint8_t v___x_1830_; 
v___x_1829_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1));
v___x_1830_ = l_Lean_Syntax_isOfKind(v_x_1826_, v___x_1829_);
if (v___x_1830_ == 0)
{
lean_object* v___x_1831_; lean_object* v___x_1832_; 
v___x_1831_ = lean_box(1);
v___x_1832_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1832_, 0, v___x_1831_);
lean_ctor_set(v___x_1832_, 1, v_a_1828_);
return v___x_1832_;
}
else
{
lean_object* v_quotContext_1833_; lean_object* v_currMacroScope_1834_; lean_object* v_ref_1835_; uint8_t v___x_1836_; lean_object* v___x_1837_; lean_object* v___x_1838_; lean_object* v___x_1839_; lean_object* v___x_1840_; lean_object* v___x_1841_; lean_object* v___x_1842_; lean_object* v___x_1843_; 
v_quotContext_1833_ = lean_ctor_get(v_a_1827_, 1);
v_currMacroScope_1834_ = lean_ctor_get(v_a_1827_, 2);
v_ref_1835_ = lean_ctor_get(v_a_1827_, 5);
v___x_1836_ = 0;
v___x_1837_ = l_Lean_SourceInfo_fromRef(v_ref_1835_, v___x_1836_);
v___x_1838_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_1839_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_1834_);
lean_inc(v_quotContext_1833_);
v___x_1840_ = l_Lean_addMacroScope(v_quotContext_1833_, v___x_1839_, v_currMacroScope_1834_);
v___x_1841_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_1842_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1842_, 0, v___x_1837_);
lean_ctor_set(v___x_1842_, 1, v___x_1838_);
lean_ctor_set(v___x_1842_, 2, v___x_1840_);
lean_ctor_set(v___x_1842_, 3, v___x_1841_);
v___x_1843_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1843_, 0, v___x_1842_);
lean_ctor_set(v___x_1843_, 1, v_a_1828_);
return v___x_1843_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__5__1___boxed(lean_object* v_x_1844_, lean_object* v_a_1845_, lean_object* v_a_1846_){
_start:
{
lean_object* v_res_1847_; 
v_res_1847_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__5__1(v_x_1844_, v_a_1845_, v_a_1846_);
lean_dec_ref(v_a_1845_);
return v_res_1847_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__6(lean_object* v_x_1848_, lean_object* v_a_1849_, lean_object* v_a_1850_){
_start:
{
lean_object* v___x_1851_; uint8_t v___x_1852_; 
v___x_1851_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_1848_);
v___x_1852_ = l_Lean_Syntax_isOfKind(v_x_1848_, v___x_1851_);
if (v___x_1852_ == 0)
{
lean_object* v___x_1853_; lean_object* v___x_1854_; 
lean_dec(v_x_1848_);
v___x_1853_ = lean_box(0);
v___x_1854_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1854_, 0, v___x_1853_);
lean_ctor_set(v___x_1854_, 1, v_a_1850_);
return v___x_1854_;
}
else
{
lean_object* v_ref_1855_; uint8_t v___x_1856_; lean_object* v___x_1857_; lean_object* v___x_1858_; lean_object* v___x_1859_; lean_object* v___x_1860_; lean_object* v___x_1861_; lean_object* v___x_1862_; 
v_ref_1855_ = l_Lean_replaceRef(v_x_1848_, v_a_1849_);
lean_dec(v_x_1848_);
v___x_1856_ = 0;
v___x_1857_ = l_Lean_SourceInfo_fromRef(v_ref_1855_, v___x_1856_);
lean_dec(v_ref_1855_);
v___x_1858_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__5___closed__1));
v___x_1859_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_1857_);
v___x_1860_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1860_, 0, v___x_1857_);
lean_ctor_set(v___x_1860_, 1, v___x_1859_);
v___x_1861_ = l_Lean_Syntax_node1(v___x_1857_, v___x_1858_, v___x_1860_);
v___x_1862_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1862_, 0, v___x_1861_);
lean_ctor_set(v___x_1862_, 1, v_a_1850_);
return v___x_1862_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__6___boxed(lean_object* v_x_1863_, lean_object* v_a_1864_, lean_object* v_a_1865_){
_start:
{
lean_object* v_res_1866_; 
v_res_1866_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__6(v_x_1863_, v_a_1864_, v_a_1865_);
lean_dec(v_a_1864_);
return v_res_1866_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1(lean_object* v_x_1894_, lean_object* v_a_1895_, lean_object* v_a_1896_){
_start:
{
lean_object* v___x_1897_; lean_object* v___x_1898_; uint8_t v___x_1899_; 
v___x_1897_ = lean_box(0);
v___x_1898_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1));
v___x_1899_ = l_Lean_Syntax_isOfKind(v_x_1894_, v___x_1898_);
if (v___x_1899_ == 0)
{
lean_object* v___x_1900_; lean_object* v___x_1901_; 
v___x_1900_ = lean_box(1);
v___x_1901_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1901_, 0, v___x_1900_);
lean_ctor_set(v___x_1901_, 1, v_a_1896_);
return v___x_1901_;
}
else
{
lean_object* v_quotContext_1902_; lean_object* v_currMacroScope_1903_; lean_object* v_ref_1904_; uint8_t v___x_1905_; lean_object* v___x_1906_; lean_object* v___x_1907_; lean_object* v___x_1908_; lean_object* v___x_1909_; lean_object* v___x_1910_; lean_object* v___x_1911_; lean_object* v___x_1912_; lean_object* v___x_1913_; lean_object* v___x_1914_; lean_object* v___x_1915_; lean_object* v___x_1916_; lean_object* v___x_1917_; lean_object* v___x_1918_; lean_object* v___x_1919_; lean_object* v___x_1920_; lean_object* v___x_1921_; lean_object* v___x_1922_; lean_object* v___x_1923_; lean_object* v___x_1924_; lean_object* v___x_1925_; lean_object* v___x_1926_; lean_object* v___x_1927_; lean_object* v___x_1928_; lean_object* v___x_1929_; lean_object* v___x_1930_; lean_object* v___x_1931_; lean_object* v___x_1932_; lean_object* v___x_1933_; lean_object* v___x_1934_; lean_object* v___x_1935_; lean_object* v___x_1936_; lean_object* v___x_1937_; lean_object* v___x_1938_; lean_object* v___x_1939_; lean_object* v___x_1940_; lean_object* v___x_1941_; lean_object* v___x_1942_; lean_object* v___x_1943_; lean_object* v___x_1944_; lean_object* v___x_1945_; lean_object* v___x_1946_; 
v_quotContext_1902_ = lean_ctor_get(v_a_1895_, 1);
v_currMacroScope_1903_ = lean_ctor_get(v_a_1895_, 2);
v_ref_1904_ = lean_ctor_get(v_a_1895_, 5);
v___x_1905_ = 0;
v___x_1906_ = l_Lean_SourceInfo_fromRef(v_ref_1904_, v___x_1905_);
v___x_1907_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
v___x_1908_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__6);
v___x_1909_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__7));
lean_inc_n(v_currMacroScope_1903_, 4);
lean_inc_n(v_quotContext_1902_, 4);
v___x_1910_ = l_Lean_addMacroScope(v_quotContext_1902_, v___x_1909_, v_currMacroScope_1903_);
v___x_1911_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__11));
lean_inc_n(v___x_1906_, 14);
v___x_1912_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1912_, 0, v___x_1906_);
lean_ctor_set(v___x_1912_, 1, v___x_1908_);
lean_ctor_set(v___x_1912_, 2, v___x_1910_);
lean_ctor_set(v___x_1912_, 3, v___x_1911_);
v___x_1913_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__13));
v___x_1914_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__15));
v___x_1915_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__17));
v___x_1916_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__18));
v___x_1917_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1917_, 0, v___x_1906_);
lean_ctor_set(v___x_1917_, 1, v___x_1916_);
v___x_1918_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__20));
v___x_1919_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__22);
v___x_1920_ = l_Lean_addMacroScope(v_quotContext_1902_, v___x_1897_, v_currMacroScope_1903_);
v___x_1921_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__33));
v___x_1922_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1922_, 0, v___x_1906_);
lean_ctor_set(v___x_1922_, 1, v___x_1919_);
lean_ctor_set(v___x_1922_, 2, v___x_1920_);
lean_ctor_set(v___x_1922_, 3, v___x_1921_);
v___x_1923_ = l_Lean_Syntax_node1(v___x_1906_, v___x_1918_, v___x_1922_);
v___x_1924_ = l_Lean_Syntax_node2(v___x_1906_, v___x_1915_, v___x_1917_, v___x_1923_);
v___x_1925_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
v___x_1926_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__3);
v___x_1927_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1928_ = l_Lean_addMacroScope(v_quotContext_1902_, v___x_1927_, v_currMacroScope_1903_);
v___x_1929_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__8));
v___x_1930_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1930_, 0, v___x_1906_);
lean_ctor_set(v___x_1930_, 1, v___x_1926_);
lean_ctor_set(v___x_1930_, 2, v___x_1928_);
lean_ctor_set(v___x_1930_, 3, v___x_1929_);
v___x_1931_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__59);
v___x_1932_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1933_ = l_Lean_addMacroScope(v_quotContext_1902_, v___x_1932_, v_currMacroScope_1903_);
v___x_1934_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___closed__5));
v___x_1935_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1935_, 0, v___x_1906_);
lean_ctor_set(v___x_1935_, 1, v___x_1931_);
lean_ctor_set(v___x_1935_, 2, v___x_1933_);
lean_ctor_set(v___x_1935_, 3, v___x_1934_);
v___x_1936_ = l_Lean_Syntax_node1(v___x_1906_, v___x_1913_, v___x_1935_);
v___x_1937_ = l_Lean_Syntax_node2(v___x_1906_, v___x_1907_, v___x_1930_, v___x_1936_);
v___x_1938_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__9));
v___x_1939_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1939_, 0, v___x_1906_);
lean_ctor_set(v___x_1939_, 1, v___x_1938_);
lean_inc(v___x_1937_);
v___x_1940_ = l_Lean_Syntax_node3(v___x_1906_, v___x_1925_, v___x_1937_, v___x_1939_, v___x_1937_);
v___x_1941_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__73));
v___x_1942_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1942_, 0, v___x_1906_);
lean_ctor_set(v___x_1942_, 1, v___x_1941_);
v___x_1943_ = l_Lean_Syntax_node3(v___x_1906_, v___x_1914_, v___x_1924_, v___x_1940_, v___x_1942_);
v___x_1944_ = l_Lean_Syntax_node1(v___x_1906_, v___x_1913_, v___x_1943_);
v___x_1945_ = l_Lean_Syntax_node2(v___x_1906_, v___x_1907_, v___x_1912_, v___x_1944_);
v___x_1946_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1946_, 0, v___x_1945_);
lean_ctor_set(v___x_1946_, 1, v_a_1896_);
return v___x_1946_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1___boxed(lean_object* v_x_1947_, lean_object* v_a_1948_, lean_object* v_a_1949_){
_start:
{
lean_object* v_res_1950_; 
v_res_1950_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__6__1(v_x_1947_, v_a_1948_, v_a_1949_);
lean_dec_ref(v_a_1948_);
return v_res_1950_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__9(lean_object* v_x_1951_, lean_object* v_a_1952_, lean_object* v_a_1953_){
_start:
{
lean_object* v___x_1954_; uint8_t v___x_1955_; 
v___x_1954_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__4));
lean_inc(v_x_1951_);
v___x_1955_ = l_Lean_Syntax_isOfKind(v_x_1951_, v___x_1954_);
if (v___x_1955_ == 0)
{
lean_object* v___x_1956_; lean_object* v___x_1957_; 
lean_dec(v_x_1951_);
v___x_1956_ = lean_box(0);
v___x_1957_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1957_, 0, v___x_1956_);
lean_ctor_set(v___x_1957_, 1, v_a_1953_);
return v___x_1957_;
}
else
{
lean_object* v___x_1958_; lean_object* v___x_1959_; lean_object* v___x_1960_; uint8_t v___x_1961_; 
v___x_1958_ = lean_unsigned_to_nat(0u);
v___x_1959_ = l_Lean_Syntax_getArg(v_x_1951_, v___x_1958_);
v___x_1960_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v___x_1959_);
v___x_1961_ = l_Lean_Syntax_isOfKind(v___x_1959_, v___x_1960_);
if (v___x_1961_ == 0)
{
lean_object* v___x_1962_; lean_object* v___x_1963_; 
lean_dec(v___x_1959_);
lean_dec(v_x_1951_);
v___x_1962_ = lean_box(0);
v___x_1963_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1963_, 0, v___x_1962_);
lean_ctor_set(v___x_1963_, 1, v_a_1953_);
return v___x_1963_;
}
else
{
lean_object* v___x_1964_; lean_object* v___x_1965_; uint8_t v___x_1966_; 
v___x_1964_ = lean_unsigned_to_nat(1u);
v___x_1965_ = l_Lean_Syntax_getArg(v_x_1951_, v___x_1964_);
lean_dec(v_x_1951_);
lean_inc(v___x_1965_);
v___x_1966_ = l_Lean_Syntax_matchesNull(v___x_1965_, v___x_1964_);
if (v___x_1966_ == 0)
{
lean_object* v___x_1967_; lean_object* v___x_1968_; 
lean_dec(v___x_1965_);
lean_dec(v___x_1959_);
v___x_1967_ = lean_box(0);
v___x_1968_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1968_, 0, v___x_1967_);
lean_ctor_set(v___x_1968_, 1, v_a_1953_);
return v___x_1968_;
}
else
{
lean_object* v___x_1969_; lean_object* v___x_1970_; uint8_t v___x_1971_; 
v___x_1969_ = l_Lean_Syntax_getArg(v___x_1965_, v___x_1958_);
lean_dec(v___x_1965_);
v___x_1970_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__1));
lean_inc(v___x_1969_);
v___x_1971_ = l_Lean_Syntax_isOfKind(v___x_1969_, v___x_1970_);
if (v___x_1971_ == 0)
{
lean_object* v___x_1972_; lean_object* v___x_1973_; 
lean_dec(v___x_1969_);
lean_dec(v___x_1959_);
v___x_1972_ = lean_box(0);
v___x_1973_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1973_, 0, v___x_1972_);
lean_ctor_set(v___x_1973_, 1, v_a_1953_);
return v___x_1973_;
}
else
{
lean_object* v___x_1974_; uint8_t v___x_1975_; 
v___x_1974_ = l_Lean_Syntax_getArg(v___x_1969_, v___x_1958_);
lean_inc(v___x_1974_);
v___x_1975_ = l_Lean_Syntax_isOfKind(v___x_1974_, v___x_1954_);
if (v___x_1975_ == 0)
{
lean_object* v___x_1976_; lean_object* v___x_1977_; 
lean_dec(v___x_1974_);
lean_dec(v___x_1969_);
lean_dec(v___x_1959_);
v___x_1976_ = lean_box(0);
v___x_1977_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1977_, 0, v___x_1976_);
lean_ctor_set(v___x_1977_, 1, v_a_1953_);
return v___x_1977_;
}
else
{
lean_object* v___x_1978_; lean_object* v___x_1979_; uint8_t v___x_1980_; 
v___x_1978_ = l_Lean_Syntax_getArg(v___x_1974_, v___x_1958_);
v___x_1979_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03b3n__1___closed__4));
v___x_1980_ = l_Lean_Syntax_matchesIdent(v___x_1978_, v___x_1979_);
lean_dec(v___x_1978_);
if (v___x_1980_ == 0)
{
lean_object* v___x_1981_; lean_object* v___x_1982_; 
lean_dec(v___x_1974_);
lean_dec(v___x_1969_);
lean_dec(v___x_1959_);
v___x_1981_ = lean_box(0);
v___x_1982_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1982_, 0, v___x_1981_);
lean_ctor_set(v___x_1982_, 1, v_a_1953_);
return v___x_1982_;
}
else
{
lean_object* v___x_1983_; uint8_t v___x_1984_; 
v___x_1983_ = l_Lean_Syntax_getArg(v___x_1974_, v___x_1964_);
lean_dec(v___x_1974_);
lean_inc(v___x_1983_);
v___x_1984_ = l_Lean_Syntax_matchesNull(v___x_1983_, v___x_1964_);
if (v___x_1984_ == 0)
{
lean_object* v___x_1985_; lean_object* v___x_1986_; 
lean_dec(v___x_1983_);
lean_dec(v___x_1969_);
lean_dec(v___x_1959_);
v___x_1985_ = lean_box(0);
v___x_1986_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1986_, 0, v___x_1985_);
lean_ctor_set(v___x_1986_, 1, v_a_1953_);
return v___x_1986_;
}
else
{
lean_object* v___x_1987_; lean_object* v___x_1988_; uint8_t v___x_1989_; 
v___x_1987_ = l_Lean_Syntax_getArg(v___x_1983_, v___x_1958_);
lean_dec(v___x_1983_);
v___x_1988_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__term_u03bdI__1___closed__60));
v___x_1989_ = l_Lean_Syntax_matchesIdent(v___x_1987_, v___x_1988_);
lean_dec(v___x_1987_);
if (v___x_1989_ == 0)
{
lean_object* v___x_1990_; lean_object* v___x_1991_; 
lean_dec(v___x_1969_);
lean_dec(v___x_1959_);
v___x_1990_ = lean_box(0);
v___x_1991_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1991_, 0, v___x_1990_);
lean_ctor_set(v___x_1991_, 1, v_a_1953_);
return v___x_1991_;
}
else
{
lean_object* v___x_1992_; lean_object* v___x_1993_; uint8_t v___x_1994_; 
v___x_1992_ = lean_unsigned_to_nat(2u);
v___x_1993_ = l_Lean_Syntax_getArg(v___x_1969_, v___x_1992_);
lean_dec(v___x_1969_);
lean_inc(v___x_1993_);
v___x_1994_ = l_Lean_Syntax_isOfKind(v___x_1993_, v___x_1954_);
if (v___x_1994_ == 0)
{
lean_object* v___x_1995_; lean_object* v___x_1996_; 
lean_dec(v___x_1993_);
lean_dec(v___x_1959_);
v___x_1995_ = lean_box(0);
v___x_1996_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1996_, 0, v___x_1995_);
lean_ctor_set(v___x_1996_, 1, v_a_1953_);
return v___x_1996_;
}
else
{
lean_object* v___x_1997_; uint8_t v___x_1998_; 
v___x_1997_ = l_Lean_Syntax_getArg(v___x_1993_, v___x_1958_);
v___x_1998_ = l_Lean_Syntax_matchesIdent(v___x_1997_, v___x_1979_);
lean_dec(v___x_1997_);
if (v___x_1998_ == 0)
{
lean_object* v___x_1999_; lean_object* v___x_2000_; 
lean_dec(v___x_1993_);
lean_dec(v___x_1959_);
v___x_1999_ = lean_box(0);
v___x_2000_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2000_, 0, v___x_1999_);
lean_ctor_set(v___x_2000_, 1, v_a_1953_);
return v___x_2000_;
}
else
{
lean_object* v___x_2001_; uint8_t v___x_2002_; 
v___x_2001_ = l_Lean_Syntax_getArg(v___x_1993_, v___x_1964_);
lean_dec(v___x_1993_);
lean_inc(v___x_2001_);
v___x_2002_ = l_Lean_Syntax_matchesNull(v___x_2001_, v___x_1964_);
if (v___x_2002_ == 0)
{
lean_object* v___x_2003_; lean_object* v___x_2004_; 
lean_dec(v___x_2001_);
lean_dec(v___x_1959_);
v___x_2003_ = lean_box(0);
v___x_2004_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2004_, 0, v___x_2003_);
lean_ctor_set(v___x_2004_, 1, v_a_1953_);
return v___x_2004_;
}
else
{
lean_object* v___x_2005_; uint8_t v___x_2006_; 
v___x_2005_ = l_Lean_Syntax_getArg(v___x_2001_, v___x_1958_);
lean_dec(v___x_2001_);
v___x_2006_ = l_Lean_Syntax_matchesIdent(v___x_2005_, v___x_1988_);
lean_dec(v___x_2005_);
if (v___x_2006_ == 0)
{
lean_object* v___x_2007_; lean_object* v___x_2008_; 
lean_dec(v___x_1959_);
v___x_2007_ = lean_box(0);
v___x_2008_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2008_, 0, v___x_2007_);
lean_ctor_set(v___x_2008_, 1, v_a_1953_);
return v___x_2008_;
}
else
{
lean_object* v_ref_2009_; uint8_t v___x_2010_; lean_object* v___x_2011_; lean_object* v___x_2012_; lean_object* v___x_2013_; lean_object* v___x_2014_; lean_object* v___x_2015_; lean_object* v___x_2016_; 
v_ref_2009_ = l_Lean_replaceRef(v___x_1959_, v_a_1952_);
lean_dec(v___x_1959_);
v___x_2010_ = 0;
v___x_2011_ = l_Lean_SourceInfo_fromRef(v_ref_2009_, v___x_2010_);
lean_dec(v_ref_2009_);
v___x_2012_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n__6___closed__1));
v___x_2013_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_term_u03b3n___closed__2));
lean_inc(v___x_2011_);
v___x_2014_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2014_, 0, v___x_2011_);
lean_ctor_set(v___x_2014_, 1, v___x_2013_);
v___x_2015_ = l_Lean_Syntax_node1(v___x_2011_, v___x_2012_, v___x_2014_);
v___x_2016_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2016_, 0, v___x_2015_);
lean_ctor_set(v___x_2016_, 1, v_a_1953_);
return v___x_2016_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__9___boxed(lean_object* v_x_2017_, lean_object* v_a_2018_, lean_object* v_a_2019_){
_start:
{
lean_object* v_res_2020_; 
v_res_2020_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__9(v_x_2017_, v_a_2018_, v_a_2019_);
lean_dec(v_a_2018_);
return v_res_2020_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__6__1(lean_object* v_x_2030_, lean_object* v_a_2031_, lean_object* v_a_2032_){
_start:
{
lean_object* v___x_2033_; uint8_t v___x_2034_; 
v___x_2033_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1));
v___x_2034_ = l_Lean_Syntax_isOfKind(v_x_2030_, v___x_2033_);
if (v___x_2034_ == 0)
{
lean_object* v___x_2035_; lean_object* v___x_2036_; 
v___x_2035_ = lean_box(1);
v___x_2036_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2036_, 0, v___x_2035_);
lean_ctor_set(v___x_2036_, 1, v_a_2032_);
return v___x_2036_;
}
else
{
lean_object* v_quotContext_2037_; lean_object* v_currMacroScope_2038_; lean_object* v_ref_2039_; uint8_t v___x_2040_; lean_object* v___x_2041_; lean_object* v___x_2042_; lean_object* v___x_2043_; lean_object* v___x_2044_; lean_object* v___x_2045_; lean_object* v___x_2046_; lean_object* v___x_2047_; 
v_quotContext_2037_ = lean_ctor_get(v_a_2031_, 1);
v_currMacroScope_2038_ = lean_ctor_get(v_a_2031_, 2);
v_ref_2039_ = lean_ctor_get(v_a_2031_, 5);
v___x_2040_ = 0;
v___x_2041_ = l_Lean_SourceInfo_fromRef(v_ref_2039_, v___x_2040_);
v___x_2042_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__1);
v___x_2043_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__3));
lean_inc(v_currMacroScope_2038_);
lean_inc(v_quotContext_2037_);
v___x_2044_ = l_Lean_addMacroScope(v_quotContext_2037_, v___x_2043_, v_currMacroScope_2038_);
v___x_2045_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__1___closed__6));
v___x_2046_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2046_, 0, v___x_2041_);
lean_ctor_set(v___x_2046_, 1, v___x_2042_);
lean_ctor_set(v___x_2046_, 2, v___x_2044_);
lean_ctor_set(v___x_2046_, 3, v___x_2045_);
v___x_2047_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2047_, 0, v___x_2046_);
lean_ctor_set(v___x_2047_, 1, v_a_2032_);
return v___x_2047_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__6__1___boxed(lean_object* v_x_2048_, lean_object* v_a_2049_, lean_object* v_a_2050_){
_start:
{
lean_object* v_res_2051_; 
v_res_2051_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______macroRules____private__TensorEngine__Proofs__DepthRay__InitLimit__0__TensorEngine__DepthRay__termMs__6__1(v_x_2048_, v_a_2049_, v_a_2050_);
lean_dec_ref(v_a_2049_);
return v_res_2051_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__7(lean_object* v_x_2052_, lean_object* v_a_2053_, lean_object* v_a_2054_){
_start:
{
lean_object* v___x_2055_; uint8_t v___x_2056_; 
v___x_2055_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__stdG__1___closed__1));
lean_inc(v_x_2052_);
v___x_2056_ = l_Lean_Syntax_isOfKind(v_x_2052_, v___x_2055_);
if (v___x_2056_ == 0)
{
lean_object* v___x_2057_; lean_object* v___x_2058_; 
lean_dec(v_x_2052_);
v___x_2057_ = lean_box(0);
v___x_2058_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2058_, 0, v___x_2057_);
lean_ctor_set(v___x_2058_, 1, v_a_2054_);
return v___x_2058_;
}
else
{
lean_object* v_ref_2059_; uint8_t v___x_2060_; lean_object* v___x_2061_; lean_object* v___x_2062_; lean_object* v___x_2063_; lean_object* v___x_2064_; lean_object* v___x_2065_; lean_object* v___x_2066_; 
v_ref_2059_ = l_Lean_replaceRef(v_x_2052_, v_a_2053_);
lean_dec(v_x_2052_);
v___x_2060_ = 0;
v___x_2061_ = l_Lean_SourceInfo_fromRef(v_ref_2059_, v___x_2060_);
lean_dec(v_ref_2059_);
v___x_2062_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs__6___closed__1));
v___x_2063_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay_termMs___closed__2));
lean_inc(v___x_2061_);
v___x_2064_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2064_, 0, v___x_2061_);
lean_ctor_set(v___x_2064_, 1, v___x_2063_);
v___x_2065_ = l_Lean_Syntax_node1(v___x_2061_, v___x_2062_, v___x_2064_);
v___x_2066_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2066_, 0, v___x_2065_);
lean_ctor_set(v___x_2066_, 1, v_a_2054_);
return v___x_2066_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__7___boxed(lean_object* v_x_2067_, lean_object* v_a_2068_, lean_object* v_a_2069_){
_start:
{
lean_object* v_res_2070_; 
v_res_2070_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_InitLimit_0__TensorEngine_DepthRay___aux__TensorEngine__Proofs__DepthRay__InitLimit______unexpand__TensorEngine__Programs__Stab__ms__7(v_x_2067_, v_a_2068_, v_a_2069_);
lean_dec(v_a_2068_);
return v_res_2070_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_StreamScale(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_InitLimit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_StreamScale(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
