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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg___lam__0(lean_object* v_i_1_, lean_object* v_b_2_, lean_object* v_l_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_i_1_);
lean_ctor_set(v___x_4_, 1, v_l_3_);
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v_b_2_);
lean_ctor_set(v___x_5_, 1, v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg(lean_object* v_n_6_, lean_object* v_b_7_, lean_object* v_i_8_){
_start:
{
lean_object* v___f_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
v___f_9_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg___lam__0), 3, 2);
lean_closure_set(v___f_9_, 0, v_i_8_);
lean_closure_set(v___f_9_, 1, v_b_7_);
v___x_10_ = l_List_finRange(v_n_6_);
v___x_11_ = lp_mathlib_Finset_map___redArg(v___f_9_, v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel(lean_object* v_M_12_, lean_object* v_n_13_, lean_object* v_b_14_, lean_object* v_i_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg(v_n_13_, v_b_14_, v_i_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___boxed(lean_object* v_M_17_, lean_object* v_n_18_, lean_object* v_b_19_, lean_object* v_i_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_GenX_rowSel(v_M_17_, v_n_18_, v_b_19_, v_i_20_);
lean_dec(v_M_17_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(lean_object* v_n_22_, lean_object* v_w_u2080_23_, lean_object* v_wv_24_, lean_object* v_wU_25_, lean_object* v_x_26_){
_start:
{
if (lean_obj_tag(v_x_26_) == 0)
{
lean_object* v_val_27_; lean_object* v_fst_28_; lean_object* v_snd_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_wv_24_);
lean_dec(v_w_u2080_23_);
v_val_27_ = lean_ctor_get(v_x_26_, 0);
lean_inc(v_val_27_);
lean_dec_ref_known(v_x_26_, 1);
v_fst_28_ = lean_ctor_get(v_val_27_, 0);
lean_inc(v_fst_28_);
v_snd_29_ = lean_ctor_get(v_val_27_, 1);
lean_inc(v_snd_29_);
lean_dec(v_val_27_);
v___x_30_ = lean_apply_1(v_wU_25_, v_snd_29_);
v___x_31_ = lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg(v_n_22_, v___x_30_, v_fst_28_);
return v___x_31_;
}
else
{
lean_object* v_val_32_; 
lean_dec_ref(v_wU_25_);
v_val_32_ = lean_ctor_get(v_x_26_, 0);
lean_inc(v_val_32_);
lean_dec_ref_known(v_x_26_, 1);
if (lean_obj_tag(v_val_32_) == 0)
{
lean_object* v_val_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_wv_24_);
lean_dec(v_n_22_);
v_val_33_ = lean_ctor_get(v_val_32_, 0);
lean_inc(v_val_33_);
lean_dec_ref_known(v_val_32_, 1);
v___x_34_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_34_, 0, v_w_u2080_23_);
lean_ctor_set(v___x_34_, 1, v_val_33_);
v___x_35_ = lean_box(0);
v___x_36_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_36_, 0, v___x_34_);
lean_ctor_set(v___x_36_, 1, v___x_35_);
return v___x_36_;
}
else
{
lean_object* v_val_37_; lean_object* v___x_38_; 
lean_dec(v_w_u2080_23_);
v_val_37_ = lean_ctor_get(v_val_32_, 0);
lean_inc(v_val_37_);
lean_dec_ref_known(v_val_32_, 1);
v___x_38_ = lp_TensorEngine_TensorEngine_Programs_GenX_rowSel___redArg(v_n_22_, v_wv_24_, v_val_37_);
return v___x_38_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD(lean_object* v_M_39_, lean_object* v_n_40_, lean_object* v_d_41_, lean_object* v_w_u2080_42_, lean_object* v_wv_43_, lean_object* v_wU_44_, lean_object* v_x_45_){
_start:
{
lean_object* v___x_46_; 
v___x_46_ = lp_TensorEngine_TensorEngine_Programs_GenX_selD___redArg(v_n_40_, v_w_u2080_42_, v_wv_43_, v_wU_44_, v_x_45_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_selD___boxed(lean_object* v_M_47_, lean_object* v_n_48_, lean_object* v_d_49_, lean_object* v_w_u2080_50_, lean_object* v_wv_51_, lean_object* v_wU_52_, lean_object* v_x_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine_TensorEngine_Programs_GenX_selD(v_M_47_, v_n_48_, v_d_49_, v_w_u2080_50_, v_wv_51_, v_wU_52_, v_x_53_);
lean_dec(v_d_49_);
lean_dec(v_M_47_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0(lean_object* v_y_55_, lean_object* v_i_56_, lean_object* v_j_57_){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; 
v___x_58_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_58_, 0, v_i_56_);
lean_ctor_set(v___x_58_, 1, v_j_57_);
v___x_59_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_59_, 0, v___x_58_);
v___x_60_ = lean_apply_1(v_y_55_, v___x_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1(lean_object* v_y_61_, lean_object* v_i_62_, lean_object* v_j_63_){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_64_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_64_, 0, v_i_62_);
lean_ctor_set(v___x_64_, 1, v_j_63_);
v___x_65_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_65_, 0, v___x_64_);
v___x_66_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
v___x_67_ = lean_apply_1(v_y_61_, v___x_66_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2(lean_object* v_y_68_, lean_object* v_i_69_){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_70_, 0, v_i_69_);
v___x_71_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_71_, 0, v___x_70_);
v___x_72_ = lean_apply_1(v_y_68_, v___x_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(lean_object* v_y_73_){
_start:
{
lean_object* v___f_74_; lean_object* v___f_75_; lean_object* v___f_76_; lean_object* v___x_77_; lean_object* v___x_78_; 
lean_inc_n(v_y_73_, 2);
v___f_74_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__0), 3, 1);
lean_closure_set(v___f_74_, 0, v_y_73_);
v___f_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__1), 3, 1);
lean_closure_set(v___f_75_, 0, v_y_73_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg___lam__2), 2, 1);
lean_closure_set(v___f_76_, 0, v_y_73_);
v___x_77_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_77_, 0, v___f_75_);
lean_ctor_set(v___x_77_, 1, v___f_76_);
v___x_78_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_78_, 0, v___f_74_);
lean_ctor_set(v___x_78_, 1, v___x_77_);
return v___x_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(lean_object* v_n_79_, lean_object* v_d_80_, lean_object* v_y_81_){
_start:
{
lean_object* v___x_82_; 
v___x_82_ = lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___redArg(v_y_81_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_shapeD___boxed(lean_object* v_n_83_, lean_object* v_d_84_, lean_object* v_y_85_){
_start:
{
lean_object* v_res_86_; 
v_res_86_ = lp_TensorEngine_TensorEngine_Programs_GenX_shapeD(v_n_83_, v_d_84_, v_y_85_);
lean_dec(v_d_84_);
lean_dec(v_n_83_);
return v_res_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___redArg(lean_object* v_x_87_, lean_object* v_h__1_88_, lean_object* v_h__2_89_, lean_object* v_h__3_90_){
_start:
{
if (lean_obj_tag(v_x_87_) == 0)
{
lean_object* v_val_91_; lean_object* v_fst_92_; lean_object* v_snd_93_; lean_object* v___x_94_; 
lean_dec(v_h__3_90_);
lean_dec(v_h__2_89_);
v_val_91_ = lean_ctor_get(v_x_87_, 0);
lean_inc(v_val_91_);
lean_dec_ref_known(v_x_87_, 1);
v_fst_92_ = lean_ctor_get(v_val_91_, 0);
lean_inc(v_fst_92_);
v_snd_93_ = lean_ctor_get(v_val_91_, 1);
lean_inc(v_snd_93_);
lean_dec(v_val_91_);
v___x_94_ = lean_apply_2(v_h__1_88_, v_fst_92_, v_snd_93_);
return v___x_94_;
}
else
{
lean_object* v_val_95_; 
lean_dec(v_h__1_88_);
v_val_95_ = lean_ctor_get(v_x_87_, 0);
lean_inc(v_val_95_);
lean_dec_ref_known(v_x_87_, 1);
if (lean_obj_tag(v_val_95_) == 0)
{
lean_object* v_val_96_; lean_object* v_fst_97_; lean_object* v_snd_98_; lean_object* v___x_99_; 
lean_dec(v_h__3_90_);
v_val_96_ = lean_ctor_get(v_val_95_, 0);
lean_inc(v_val_96_);
lean_dec_ref_known(v_val_95_, 1);
v_fst_97_ = lean_ctor_get(v_val_96_, 0);
lean_inc(v_fst_97_);
v_snd_98_ = lean_ctor_get(v_val_96_, 1);
lean_inc(v_snd_98_);
lean_dec(v_val_96_);
v___x_99_ = lean_apply_2(v_h__2_89_, v_fst_97_, v_snd_98_);
return v___x_99_;
}
else
{
lean_object* v_val_100_; lean_object* v___x_101_; 
lean_dec(v_h__2_89_);
v_val_100_ = lean_ctor_get(v_val_95_, 0);
lean_inc(v_val_100_);
lean_dec_ref_known(v_val_95_, 1);
v___x_101_ = lean_apply_1(v_h__3_90_, v_val_100_);
return v___x_101_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(lean_object* v_n_102_, lean_object* v_d_103_, lean_object* v_motive_104_, lean_object* v_x_105_, lean_object* v_h__1_106_, lean_object* v_h__2_107_, lean_object* v_h__3_108_){
_start:
{
if (lean_obj_tag(v_x_105_) == 0)
{
lean_object* v_val_109_; lean_object* v_fst_110_; lean_object* v_snd_111_; lean_object* v___x_112_; 
lean_dec(v_h__3_108_);
lean_dec(v_h__2_107_);
v_val_109_ = lean_ctor_get(v_x_105_, 0);
lean_inc(v_val_109_);
lean_dec_ref_known(v_x_105_, 1);
v_fst_110_ = lean_ctor_get(v_val_109_, 0);
lean_inc(v_fst_110_);
v_snd_111_ = lean_ctor_get(v_val_109_, 1);
lean_inc(v_snd_111_);
lean_dec(v_val_109_);
v___x_112_ = lean_apply_2(v_h__1_106_, v_fst_110_, v_snd_111_);
return v___x_112_;
}
else
{
lean_object* v_val_113_; 
lean_dec(v_h__1_106_);
v_val_113_ = lean_ctor_get(v_x_105_, 0);
lean_inc(v_val_113_);
lean_dec_ref_known(v_x_105_, 1);
if (lean_obj_tag(v_val_113_) == 0)
{
lean_object* v_val_114_; lean_object* v_fst_115_; lean_object* v_snd_116_; lean_object* v___x_117_; 
lean_dec(v_h__3_108_);
v_val_114_ = lean_ctor_get(v_val_113_, 0);
lean_inc(v_val_114_);
lean_dec_ref_known(v_val_113_, 1);
v_fst_115_ = lean_ctor_get(v_val_114_, 0);
lean_inc(v_fst_115_);
v_snd_116_ = lean_ctor_get(v_val_114_, 1);
lean_inc(v_snd_116_);
lean_dec(v_val_114_);
v___x_117_ = lean_apply_2(v_h__2_107_, v_fst_115_, v_snd_116_);
return v___x_117_;
}
else
{
lean_object* v_val_118_; lean_object* v___x_119_; 
lean_dec(v_h__2_107_);
v_val_118_ = lean_ctor_get(v_val_113_, 0);
lean_inc(v_val_118_);
lean_dec_ref_known(v_val_113_, 1);
v___x_119_ = lean_apply_1(v_h__3_108_, v_val_118_);
return v___x_119_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter___boxed(lean_object* v_n_120_, lean_object* v_d_121_, lean_object* v_motive_122_, lean_object* v_x_123_, lean_object* v_h__1_124_, lean_object* v_h__2_125_, lean_object* v_h__3_126_){
_start:
{
lean_object* v_res_127_; 
v_res_127_ = lp_TensorEngine___private_TensorEngine_Proofs_NetLaw_Transport_0__TensorEngine_Programs_GenX_selD_match__1_splitter(v_n_120_, v_d_121_, v_motive_122_, v_x_123_, v_h__1_124_, v_h__2_125_, v_h__3_126_);
lean_dec(v_d_121_);
lean_dec(v_n_120_);
return v_res_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; 
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__10));
v___x_155_ = l_Lean_mkAtom(v___x_154_);
return v___x_155_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__12);
v___x_157_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_158_ = lean_array_push(v___x_157_, v___x_156_);
return v___x_158_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__16));
v___x_170_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_171_ = lean_array_push(v___x_170_, v___x_169_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__17);
v___x_173_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__15));
v___x_174_ = lean_box(2);
v___x_175_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_175_, 0, v___x_174_);
lean_ctor_set(v___x_175_, 1, v___x_173_);
lean_ctor_set(v___x_175_, 2, v___x_172_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__18);
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__13);
v___x_178_ = lean_array_push(v___x_177_, v___x_176_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__19);
v___x_180_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__11));
v___x_181_ = lean_box(2);
v___x_182_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_182_, 0, v___x_181_);
lean_ctor_set(v___x_182_, 1, v___x_180_);
lean_ctor_set(v___x_182_, 2, v___x_179_);
return v___x_182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21(void){
_start:
{
lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; 
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__20);
v___x_184_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_185_ = lean_array_push(v___x_184_, v___x_183_);
return v___x_185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22(void){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__21);
v___x_187_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__9));
v___x_188_ = lean_box(2);
v___x_189_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_189_, 0, v___x_188_);
lean_ctor_set(v___x_189_, 1, v___x_187_);
lean_ctor_set(v___x_189_, 2, v___x_186_);
return v___x_189_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23(void){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; 
v___x_190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__22);
v___x_191_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_192_ = lean_array_push(v___x_191_, v___x_190_);
return v___x_192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24(void){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__23);
v___x_194_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__7));
v___x_195_ = lean_box(2);
v___x_196_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_196_, 0, v___x_195_);
lean_ctor_set(v___x_196_, 1, v___x_194_);
lean_ctor_set(v___x_196_, 2, v___x_193_);
return v___x_196_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25(void){
_start:
{
lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_197_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__24);
v___x_198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__5));
v___x_199_ = lean_array_push(v___x_198_, v___x_197_);
return v___x_199_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_200_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__25);
v___x_201_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__4));
v___x_202_ = lean_box(2);
v___x_203_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_203_, 0, v___x_202_);
lean_ctor_set(v___x_203_, 1, v___x_201_);
lean_ctor_set(v___x_203_, 2, v___x_200_);
return v___x_203_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1(void){
_start:
{
lean_object* v___x_204_; 
v___x_204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26, &lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_blkI___auto__1___closed__26);
return v___x_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg(lean_object* v_k_205_){
_start:
{
lean_inc(v_k_205_);
return v_k_205_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg___boxed(lean_object* v_k_206_){
_start:
{
lean_object* v_res_207_; 
v_res_207_ = lp_TensorEngine_TensorEngine_Programs_GenX_blkI___redArg(v_k_206_);
lean_dec(v_k_206_);
return v_res_207_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI(lean_object* v_M_208_, lean_object* v_hM_209_, lean_object* v_k_210_, lean_object* v_hk_211_){
_start:
{
lean_inc(v_k_210_);
return v_k_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_blkI___boxed(lean_object* v_M_212_, lean_object* v_hM_213_, lean_object* v_k_214_, lean_object* v_hk_215_){
_start:
{
lean_object* v_res_216_; 
v_res_216_ = lp_TensorEngine_TensorEngine_Programs_GenX_blkI(v_M_212_, v_hM_213_, v_k_214_, v_hk_215_);
lean_dec(v_k_214_);
lean_dec(v_M_212_);
return v_res_216_;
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
