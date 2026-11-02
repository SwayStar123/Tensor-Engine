// Lean compiler output
// Module: TensorEngine.Proofs.NetLaw.Transport
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.Iid public import TensorEngine.Proofs.NetLaw.Lemmas public import TensorEngine.Proofs.Programs.InProb.Prob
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_map___redArg(lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Lean_mkAtom(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "omega"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10_value),LEAN_SCALAR_PTR_LITERAL(138, 49, 229, 237, 137, 52, 176, 206)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__16_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__0(lean_object* v_wU_1_, lean_object* v_snd_2_, lean_object* v_fst_3_, lean_object* v_l_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_apply_1(v_wU_1_, v_snd_2_);
v___x_6_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_6_, 0, v_fst_3_);
lean_ctor_set(v___x_6_, 1, v_l_4_);
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_5_);
lean_ctor_set(v___x_7_, 1, v___x_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__1(lean_object* v_val_8_, lean_object* v_wv_9_, lean_object* v_l_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_11_, 0, v_val_8_);
lean_ctor_set(v___x_11_, 1, v_l_10_);
v___x_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_12_, 0, v_wv_9_);
lean_ctor_set(v___x_12_, 1, v___x_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(lean_object* v_n_13_, lean_object* v_w_u2080_14_, lean_object* v_wv_15_, lean_object* v_wU_16_, lean_object* v_x_17_){
_start:
{
if (lean_obj_tag(v_x_17_) == 0)
{
lean_object* v_val_18_; lean_object* v_fst_19_; lean_object* v_snd_20_; lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
lean_dec(v_wv_15_);
lean_dec(v_w_u2080_14_);
v_val_18_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_val_18_);
lean_dec_ref_known(v_x_17_, 1);
v_fst_19_ = lean_ctor_get(v_val_18_, 0);
lean_inc(v_fst_19_);
v_snd_20_ = lean_ctor_get(v_val_18_, 1);
lean_inc(v_snd_20_);
lean_dec(v_val_18_);
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__0), 4, 3);
lean_closure_set(v___f_21_, 0, v_wU_16_);
lean_closure_set(v___f_21_, 1, v_snd_20_);
lean_closure_set(v___f_21_, 2, v_fst_19_);
v___x_22_ = l_List_finRange(v_n_13_);
v___x_23_ = lp_mathlib_Finset_map___redArg(v___f_21_, v___x_22_);
return v___x_23_;
}
else
{
lean_object* v_val_24_; 
lean_dec_ref(v_wU_16_);
v_val_24_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_val_24_);
lean_dec_ref_known(v_x_17_, 1);
if (lean_obj_tag(v_val_24_) == 0)
{
lean_object* v_val_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
lean_dec(v_wv_15_);
lean_dec(v_n_13_);
v_val_25_ = lean_ctor_get(v_val_24_, 0);
lean_inc(v_val_25_);
lean_dec_ref_known(v_val_24_, 1);
v___x_26_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_26_, 0, v_w_u2080_14_);
lean_ctor_set(v___x_26_, 1, v_val_25_);
v___x_27_ = lean_box(0);
v___x_28_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_28_, 0, v___x_26_);
lean_ctor_set(v___x_28_, 1, v___x_27_);
return v___x_28_;
}
else
{
lean_object* v_val_29_; lean_object* v___f_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
lean_dec(v_w_u2080_14_);
v_val_29_ = lean_ctor_get(v_val_24_, 0);
lean_inc(v_val_29_);
lean_dec_ref_known(v_val_24_, 1);
v___f_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg___lam__1), 3, 2);
lean_closure_set(v___f_30_, 0, v_val_29_);
lean_closure_set(v___f_30_, 1, v_wv_15_);
v___x_31_ = l_List_finRange(v_n_13_);
v___x_32_ = lp_mathlib_Finset_map___redArg(v___f_30_, v___x_31_);
return v___x_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD(lean_object* v_M_33_, lean_object* v_n_34_, lean_object* v_d_35_, lean_object* v_w_u2080_36_, lean_object* v_wv_37_, lean_object* v_wU_38_, lean_object* v_x_39_){
_start:
{
lean_object* v___x_40_; 
v___x_40_ = lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(v_n_34_, v_w_u2080_36_, v_wv_37_, v_wU_38_, v_x_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___boxed(lean_object* v_M_41_, lean_object* v_n_42_, lean_object* v_d_43_, lean_object* v_w_u2080_44_, lean_object* v_wv_45_, lean_object* v_wU_46_, lean_object* v_x_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Programs_GenX_selD(v_M_41_, v_n_42_, v_d_43_, v_w_u2080_44_, v_wv_45_, v_wU_46_, v_x_47_);
lean_dec(v_d_43_);
lean_dec(v_M_41_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___redArg(lean_object* v_x_49_, lean_object* v_h__1_50_, lean_object* v_h__2_51_, lean_object* v_h__3_52_){
_start:
{
if (lean_obj_tag(v_x_49_) == 0)
{
lean_object* v_val_53_; lean_object* v_fst_54_; lean_object* v_snd_55_; lean_object* v___x_56_; 
lean_dec(v_h__3_52_);
lean_dec(v_h__2_51_);
v_val_53_ = lean_ctor_get(v_x_49_, 0);
lean_inc(v_val_53_);
lean_dec_ref_known(v_x_49_, 1);
v_fst_54_ = lean_ctor_get(v_val_53_, 0);
lean_inc(v_fst_54_);
v_snd_55_ = lean_ctor_get(v_val_53_, 1);
lean_inc(v_snd_55_);
lean_dec(v_val_53_);
v___x_56_ = lean_apply_2(v_h__1_50_, v_fst_54_, v_snd_55_);
return v___x_56_;
}
else
{
lean_object* v_val_57_; 
lean_dec(v_h__1_50_);
v_val_57_ = lean_ctor_get(v_x_49_, 0);
lean_inc(v_val_57_);
lean_dec_ref_known(v_x_49_, 1);
if (lean_obj_tag(v_val_57_) == 0)
{
lean_object* v_val_58_; lean_object* v_fst_59_; lean_object* v_snd_60_; lean_object* v___x_61_; 
lean_dec(v_h__3_52_);
v_val_58_ = lean_ctor_get(v_val_57_, 0);
lean_inc(v_val_58_);
lean_dec_ref_known(v_val_57_, 1);
v_fst_59_ = lean_ctor_get(v_val_58_, 0);
lean_inc(v_fst_59_);
v_snd_60_ = lean_ctor_get(v_val_58_, 1);
lean_inc(v_snd_60_);
lean_dec(v_val_58_);
v___x_61_ = lean_apply_2(v_h__2_51_, v_fst_59_, v_snd_60_);
return v___x_61_;
}
else
{
lean_object* v_val_62_; lean_object* v___x_63_; 
lean_dec(v_h__2_51_);
v_val_62_ = lean_ctor_get(v_val_57_, 0);
lean_inc(v_val_62_);
lean_dec_ref_known(v_val_57_, 1);
v___x_63_ = lean_apply_1(v_h__3_52_, v_val_62_);
return v___x_63_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(lean_object* v_n_64_, lean_object* v_d_65_, lean_object* v_motive_66_, lean_object* v_x_67_, lean_object* v_h__1_68_, lean_object* v_h__2_69_, lean_object* v_h__3_70_){
_start:
{
if (lean_obj_tag(v_x_67_) == 0)
{
lean_object* v_val_71_; lean_object* v_fst_72_; lean_object* v_snd_73_; lean_object* v___x_74_; 
lean_dec(v_h__3_70_);
lean_dec(v_h__2_69_);
v_val_71_ = lean_ctor_get(v_x_67_, 0);
lean_inc(v_val_71_);
lean_dec_ref_known(v_x_67_, 1);
v_fst_72_ = lean_ctor_get(v_val_71_, 0);
lean_inc(v_fst_72_);
v_snd_73_ = lean_ctor_get(v_val_71_, 1);
lean_inc(v_snd_73_);
lean_dec(v_val_71_);
v___x_74_ = lean_apply_2(v_h__1_68_, v_fst_72_, v_snd_73_);
return v___x_74_;
}
else
{
lean_object* v_val_75_; 
lean_dec(v_h__1_68_);
v_val_75_ = lean_ctor_get(v_x_67_, 0);
lean_inc(v_val_75_);
lean_dec_ref_known(v_x_67_, 1);
if (lean_obj_tag(v_val_75_) == 0)
{
lean_object* v_val_76_; lean_object* v_fst_77_; lean_object* v_snd_78_; lean_object* v___x_79_; 
lean_dec(v_h__3_70_);
v_val_76_ = lean_ctor_get(v_val_75_, 0);
lean_inc(v_val_76_);
lean_dec_ref_known(v_val_75_, 1);
v_fst_77_ = lean_ctor_get(v_val_76_, 0);
lean_inc(v_fst_77_);
v_snd_78_ = lean_ctor_get(v_val_76_, 1);
lean_inc(v_snd_78_);
lean_dec(v_val_76_);
v___x_79_ = lean_apply_2(v_h__2_69_, v_fst_77_, v_snd_78_);
return v___x_79_;
}
else
{
lean_object* v_val_80_; lean_object* v___x_81_; 
lean_dec(v_h__2_69_);
v_val_80_ = lean_ctor_get(v_val_75_, 0);
lean_inc(v_val_80_);
lean_dec_ref_known(v_val_75_, 1);
v___x_81_ = lean_apply_1(v_h__3_70_, v_val_80_);
return v___x_81_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___boxed(lean_object* v_n_82_, lean_object* v_d_83_, lean_object* v_motive_84_, lean_object* v_x_85_, lean_object* v_h__1_86_, lean_object* v_h__2_87_, lean_object* v_h__3_88_){
_start:
{
lean_object* v_res_89_; 
v_res_89_ = lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(v_n_82_, v_d_83_, v_motive_84_, v_x_85_, v_h__1_86_, v_h__2_87_, v_h__3_88_);
lean_dec(v_d_83_);
lean_dec(v_n_82_);
return v_res_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0(lean_object* v_y_90_, lean_object* v_i_91_, lean_object* v_j_92_){
_start:
{
lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_93_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_93_, 0, v_i_91_);
lean_ctor_set(v___x_93_, 1, v_j_92_);
v___x_94_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_94_, 0, v___x_93_);
v___x_95_ = lean_apply_1(v_y_90_, v___x_94_);
return v___x_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1(lean_object* v_y_96_, lean_object* v_i_97_, lean_object* v_j_98_){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; 
v___x_99_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_99_, 0, v_i_97_);
lean_ctor_set(v___x_99_, 1, v_j_98_);
v___x_100_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_100_, 0, v___x_99_);
v___x_101_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
v___x_102_ = lean_apply_1(v_y_96_, v___x_101_);
return v___x_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2(lean_object* v_y_103_, lean_object* v_i_104_){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; 
v___x_105_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_105_, 0, v_i_104_);
v___x_106_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_106_, 0, v___x_105_);
v___x_107_ = lean_apply_1(v_y_103_, v___x_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(lean_object* v_y_108_){
_start:
{
lean_object* v___f_109_; lean_object* v___f_110_; lean_object* v___f_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
lean_inc_n(v_y_108_, 2);
v___f_109_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0), 3, 1);
lean_closure_set(v___f_109_, 0, v_y_108_);
v___f_110_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1), 3, 1);
lean_closure_set(v___f_110_, 0, v_y_108_);
v___f_111_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2), 2, 1);
lean_closure_set(v___f_111_, 0, v_y_108_);
v___x_112_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_112_, 0, v___f_110_);
lean_ctor_set(v___x_112_, 1, v___f_111_);
v___x_113_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_113_, 0, v___f_109_);
lean_ctor_set(v___x_113_, 1, v___x_112_);
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(lean_object* v_n_114_, lean_object* v_d_115_, lean_object* v_y_116_){
_start:
{
lean_object* v___x_117_; 
v___x_117_ = lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(v_y_116_);
return v___x_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___boxed(lean_object* v_n_118_, lean_object* v_d_119_, lean_object* v_y_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(v_n_118_, v_d_119_, v_y_120_);
lean_dec(v_d_119_);
lean_dec(v_n_118_);
return v_res_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12(void){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_148_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10));
v___x_149_ = l_Lean_mkAtom(v___x_148_);
return v___x_149_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13(void){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; 
v___x_150_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12);
v___x_151_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_152_ = lean_array_push(v___x_151_, v___x_150_);
return v___x_152_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17(void){
_start:
{
lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__16));
v___x_164_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_165_ = lean_array_push(v___x_164_, v___x_163_);
return v___x_165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18(void){
_start:
{
lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_166_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17);
v___x_167_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15));
v___x_168_ = lean_box(2);
v___x_169_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_169_, 0, v___x_168_);
lean_ctor_set(v___x_169_, 1, v___x_167_);
lean_ctor_set(v___x_169_, 2, v___x_166_);
return v___x_169_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19(void){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18);
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13);
v___x_172_ = lean_array_push(v___x_171_, v___x_170_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; 
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19);
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11));
v___x_175_ = lean_box(2);
v___x_176_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_176_, 0, v___x_175_);
lean_ctor_set(v___x_176_, 1, v___x_174_);
lean_ctor_set(v___x_176_, 2, v___x_173_);
return v___x_176_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21(void){
_start:
{
lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; 
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20);
v___x_178_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_179_ = lean_array_push(v___x_178_, v___x_177_);
return v___x_179_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22(void){
_start:
{
lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21);
v___x_181_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9));
v___x_182_ = lean_box(2);
v___x_183_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_183_, 0, v___x_182_);
lean_ctor_set(v___x_183_, 1, v___x_181_);
lean_ctor_set(v___x_183_, 2, v___x_180_);
return v___x_183_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23(void){
_start:
{
lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; 
v___x_184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22);
v___x_185_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_186_ = lean_array_push(v___x_185_, v___x_184_);
return v___x_186_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24(void){
_start:
{
lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; 
v___x_187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23);
v___x_188_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7));
v___x_189_ = lean_box(2);
v___x_190_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_190_, 0, v___x_189_);
lean_ctor_set(v___x_190_, 1, v___x_188_);
lean_ctor_set(v___x_190_, 2, v___x_187_);
return v___x_190_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25(void){
_start:
{
lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; 
v___x_191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24);
v___x_192_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_193_ = lean_array_push(v___x_192_, v___x_191_);
return v___x_193_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26(void){
_start:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; 
v___x_194_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25);
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4));
v___x_196_ = lean_box(2);
v___x_197_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_197_, 0, v___x_196_);
lean_ctor_set(v___x_197_, 1, v___x_195_);
lean_ctor_set(v___x_197_, 2, v___x_194_);
return v___x_197_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1(void){
_start:
{
lean_object* v___x_198_; 
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg(lean_object* v_k_199_){
_start:
{
lean_inc(v_k_199_);
return v_k_199_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg___boxed(lean_object* v_k_200_){
_start:
{
lean_object* v_res_201_; 
v_res_201_ = lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg(v_k_200_);
lean_dec(v_k_200_);
return v_res_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI(lean_object* v_M_202_, lean_object* v_hM_203_, lean_object* v_k_204_, lean_object* v_hk_205_){
_start:
{
lean_inc(v_k_204_);
return v_k_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___boxed(lean_object* v_M_206_, lean_object* v_hM_207_, lean_object* v_k_208_, lean_object* v_hk_209_){
_start:
{
lean_object* v_res_210_; 
v_res_210_ = lp_TensorEngine_TensorEngine_Programs_GenX_blkI(v_M_206_, v_hM_207_, v_k_208_, v_hk_209_);
lean_dec(v_k_208_);
lean_dec(v_M_206_);
return v_res_210_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Iid(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Lemmas(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Prob(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Transport(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Iid(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Lemmas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Prob(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1 = _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
