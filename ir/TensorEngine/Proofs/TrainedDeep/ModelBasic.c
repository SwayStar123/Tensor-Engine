// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.ModelBasic
// Imports: public import Init public meta import Init public import TensorEngine.Rules.PreNormStack public import TensorEngine.Rules.Values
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
uint8_t l_instDecidableEqList___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_width(lean_object*);
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqRat___boxed(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqProd___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqBool___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqNat___boxed(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(lean_object*);
lean_object* l_instDecidableEqList___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__0_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___boxed(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_vals;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0(lean_object* v_a_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; uint8_t v___x_5_; 
v___x_3_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_4_ = lean_alloc_closure((void*)(l_instDecidableEqRat___boxed), 2, 0);
v___x_5_ = l_instDecidableEqProd___redArg(v___x_3_, v___x_4_, v_a_1_, v_b_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0___boxed(lean_object* v_a_6_, lean_object* v_b_7_){
_start:
{
uint8_t v_res_8_; lean_object* v_r_9_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__0(v_a_6_, v_b_7_);
v_r_9_ = lean_box(v_res_8_);
return v_r_9_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1(lean_object* v___f_10_, lean_object* v_a_11_, lean_object* v_b_12_){
_start:
{
uint8_t v___x_13_; 
v___x_13_ = l_instDecidableEqList___redArg(v___f_10_, v_a_11_, v_b_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1___boxed(lean_object* v___f_14_, lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
uint8_t v_res_17_; lean_object* v_r_18_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___lam__1(v___f_14_, v_a_15_, v_b_16_);
v_r_18_ = lean_box(v_res_17_);
return v_r_18_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp(lean_object* v_a_22_, lean_object* v_b_23_){
_start:
{
lean_object* v___f_24_; uint8_t v___x_25_; 
v___f_24_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__1));
v___x_25_ = l_Option_instDecidableEq___redArg(v___f_24_, v_a_22_, v_b_23_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___boxed(lean_object* v_a_26_, lean_object* v_b_27_){
_start:
{
uint8_t v_res_28_; lean_object* v_r_29_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp(v_a_26_, v_b_27_);
v_r_29_ = lean_box(v_res_28_);
return v_r_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0(void){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___boxed), 2, 0);
lean_inc_ref(v___x_30_);
v___x_31_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_31_, 0, lean_box(0));
lean_closure_set(v___x_31_, 1, lean_box(0));
lean_closure_set(v___x_31_, 2, v___x_30_);
lean_closure_set(v___x_31_, 3, v___x_30_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__0);
v___x_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___boxed), 2, 0);
v___x_34_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_34_, 0, lean_box(0));
lean_closure_set(v___x_34_, 1, lean_box(0));
lean_closure_set(v___x_34_, 2, v___x_33_);
lean_closure_set(v___x_34_, 3, v___x_32_);
return v___x_34_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal(lean_object* v_a_35_, lean_object* v_b_36_){
_start:
{
lean_object* v___f_37_; lean_object* v___x_38_; uint8_t v___x_39_; 
v___f_37_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___closed__1));
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___closed__1);
v___x_39_ = l_instDecidableEqProd___redArg(v___f_37_, v___x_38_, v_a_35_, v_b_36_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___boxed(lean_object* v_a_40_, lean_object* v_b_41_){
_start:
{
uint8_t v_res_42_; lean_object* v_r_43_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal(v_a_40_, v_b_41_);
v_r_43_ = lean_box(v_res_42_);
return v_r_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqOptExp___boxed), 2, 0);
v___x_45_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_46_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_46_, 0, lean_box(0));
lean_closure_set(v___x_46_, 1, lean_box(0));
lean_closure_set(v___x_46_, 2, v___x_45_);
lean_closure_set(v___x_46_, 3, v___x_44_);
return v___x_46_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams(lean_object* v_a_47_, lean_object* v_b_48_){
_start:
{
lean_object* v___x_49_; uint8_t v___x_50_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___closed__0);
v___x_50_ = l_instDecidableEqList___redArg(v___x_49_, v_a_47_, v_b_48_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___boxed(lean_object* v_a_51_, lean_object* v_b_52_){
_start:
{
uint8_t v_res_53_; lean_object* v_r_54_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams(v_a_51_, v_b_52_);
v_r_54_ = lean_box(v_res_53_);
return v_r_54_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0(lean_object* v_a_55_, lean_object* v_b_56_){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; uint8_t v___x_59_; 
v___x_57_ = lean_alloc_closure((void*)(l_instDecidableEqBool___boxed), 2, 0);
v___x_58_ = lean_alloc_closure((void*)(l_instDecidableEqNat___boxed), 2, 0);
v___x_59_ = l_instDecidableEqProd___redArg(v___x_57_, v___x_58_, v_a_55_, v_b_56_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0___boxed(lean_object* v_a_60_, lean_object* v_b_61_){
_start:
{
uint8_t v_res_62_; lean_object* v_r_63_; 
v_res_62_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___lam__0(v_a_60_, v_b_61_);
v_r_63_ = lean_box(v_res_62_);
return v_r_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1(void){
_start:
{
lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_65_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqChangeVal___boxed), 2, 0);
v___x_66_ = lean_alloc_closure((void*)(l_instDecidableEqList___boxed), 4, 2);
lean_closure_set(v___x_66_, 0, lean_box(0));
lean_closure_set(v___x_66_, 1, v___x_65_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2(void){
_start:
{
lean_object* v___f_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___f_67_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__0));
v___x_68_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqStreams___boxed), 2, 0);
v___x_69_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_69_, 0, lean_box(0));
lean_closure_set(v___x_69_, 1, lean_box(0));
lean_closure_set(v___x_69_, 2, v___x_68_);
lean_closure_set(v___x_69_, 3, v___f_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__2);
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__1);
v___x_72_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_72_, 0, lean_box(0));
lean_closure_set(v___x_72_, 1, lean_box(0));
lean_closure_set(v___x_72_, 2, v___x_71_);
lean_closure_set(v___x_72_, 3, v___x_70_);
return v___x_72_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation(lean_object* v_a_73_, lean_object* v_b_74_){
_start:
{
lean_object* v___x_75_; uint8_t v___x_76_; 
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___closed__3);
v___x_76_ = l_Option_instDecidableEq___redArg(v___x_75_, v_a_73_, v_b_74_);
return v___x_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation___boxed(lean_object* v_a_77_, lean_object* v_b_78_){
_start:
{
uint8_t v_res_79_; lean_object* v_r_80_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_pnDecEqEvaluation(v_a_77_, v_b_78_);
v_r_80_ = lean_box(v_res_79_);
return v_r_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = lean_unsigned_to_nat(1u);
v___x_121_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__14);
v___x_123_ = l_Rat_neg(v___x_122_);
return v___x_123_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16(void){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_124_ = lean_unsigned_to_nat(2u);
v___x_125_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_124_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; 
v___x_126_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__16);
v___x_127_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__15);
v___x_128_ = l_Rat_div(v___x_127_, v___x_126_);
return v___x_128_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18(void){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17);
v___x_130_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_width(v___x_129_);
return v___x_130_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__9));
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__18);
v___x_133_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
lean_ctor_set(v___x_133_, 1, v___x_131_);
return v___x_133_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20(void){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_134_ = lean_box(0);
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__19);
v___x_136_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_136_, 0, v___x_135_);
lean_ctor_set(v___x_136_, 1, v___x_134_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21(void){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__20);
v___x_138_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_139_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
lean_ctor_set(v___x_139_, 1, v___x_137_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__21);
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_142_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
lean_ctor_set(v___x_142_, 1, v___x_140_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22);
v___x_144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__13));
v___x_145_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
lean_ctor_set(v___x_145_, 1, v___x_143_);
return v___x_145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__23);
v___x_147_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__10));
v___x_148_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
lean_ctor_set(v___x_148_, 1, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__24);
v___x_150_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__10));
v___x_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_151_, 0, v___x_150_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__25);
v___x_153_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_154_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_154_, 0, v___x_153_);
lean_ctor_set(v___x_154_, 1, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27(void){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__26);
v___x_156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_157_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_157_, 0, v___x_156_);
lean_ctor_set(v___x_157_, 1, v___x_155_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28(void){
_start:
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__27);
v___x_159_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__5));
v___x_160_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_160_, 0, v___x_159_);
lean_ctor_set(v___x_160_, 1, v___x_158_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__28);
v___x_162_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__2));
v___x_163_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_163_, 0, v___x_162_);
lean_ctor_set(v___x_163_, 1, v___x_161_);
return v___x_163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals(void){
_start:
{
lean_object* v___x_164_; 
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__29);
return v___x_164_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0(void){
_start:
{
lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_165_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__17);
v___x_166_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(v___x_165_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1(void){
_start:
{
lean_object* v___x_167_; lean_object* v___x_168_; 
v___x_167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__0);
v___x_168_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_168_, 0, v___x_167_);
return v___x_168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__6));
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1);
v___x_171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_171_, 0, v___x_170_);
lean_ctor_set(v___x_171_, 1, v___x_169_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__2);
v___x_173_ = lean_box(0);
v___x_174_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_174_, 0, v___x_173_);
lean_ctor_set(v___x_174_, 1, v___x_172_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4(void){
_start:
{
lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_175_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__3));
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1);
v___x_177_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_177_, 0, v___x_176_);
lean_ctor_set(v___x_177_, 1, v___x_175_);
return v___x_177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5(void){
_start:
{
lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; 
v___x_178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__4);
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__1);
v___x_180_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_180_, 0, v___x_179_);
lean_ctor_set(v___x_180_, 1, v___x_178_);
return v___x_180_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6(void){
_start:
{
lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v___x_181_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__5);
v___x_182_ = lean_box(0);
v___x_183_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_183_, 0, v___x_182_);
lean_ctor_set(v___x_183_, 1, v___x_181_);
return v___x_183_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7(void){
_start:
{
lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; 
v___x_184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__22);
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__6);
v___x_186_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_186_, 0, v___x_185_);
lean_ctor_set(v___x_186_, 1, v___x_184_);
return v___x_186_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8(void){
_start:
{
lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__7);
v___x_188_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3);
v___x_189_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_189_, 0, v___x_188_);
lean_ctor_set(v___x_189_, 1, v___x_187_);
return v___x_189_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9(void){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; 
v___x_190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__8);
v___x_191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__3);
v___x_192_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_192_, 0, v___x_191_);
lean_ctor_set(v___x_192_, 1, v___x_190_);
return v___x_192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10(void){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__9);
v___x_194_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_195_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_195_, 0, v___x_194_);
lean_ctor_set(v___x_195_, 1, v___x_193_);
return v___x_195_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11(void){
_start:
{
lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; 
v___x_196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__10);
v___x_197_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__8));
v___x_198_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_198_, 0, v___x_197_);
lean_ctor_set(v___x_198_, 1, v___x_196_);
return v___x_198_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12(void){
_start:
{
lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; 
v___x_199_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__11);
v___x_200_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__5));
v___x_201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_201_, 0, v___x_200_);
lean_ctor_set(v___x_201_, 1, v___x_199_);
return v___x_201_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13(void){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; 
v___x_202_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__12);
v___x_203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals___closed__2));
v___x_204_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_204_, 0, v___x_203_);
lean_ctor_set(v___x_204_, 1, v___x_202_);
return v___x_204_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf(void){
_start:
{
lean_object* v___x_205_; 
v___x_205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13, &lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf___closed__13);
return v___x_205_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_PreNormStack(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Values(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_PreNormStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Values(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_PreNorm_vals = _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_PreNorm_vals);
lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf = _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_PreNorm_valsHalf);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
