// Lean compiler output
// Module: TensorEngine.Proofs.Solver.Check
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(lean_object*);
lean_object* l_Rat_neg(lean_object*);
uint8_t l_instDecidableEqRat_decEq(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(lean_object*, lean_object*);
uint8_t l_List_isEmpty___redArg(lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* l_List_getD___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
lean_object* lean_array_mk(lean_object*);
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
size_t lean_usize_of_nat(lean_object*);
uint8_t lean_usize_dec_eq(size_t, size_t);
size_t lean_usize_sub(size_t, size_t);
lean_object* lean_array_uget_borrowed(lean_object*, size_t);
lean_object* l_Rat_add(lean_object*, lean_object*);
lean_object* l_Rat_sub(lean_object*, lean_object*);
uint8_t l_Rat_instDecidableLe(lean_object*, lean_object*);
uint8_t l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(lean_object*, lean_object*);
uint8_t l_Rat_blt(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_instDecidableEqNat___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqRat___boxed(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqList___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_eraseIdxTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_setTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_Rat_mul___boxed(lean_object*, lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_zipWithTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_zipWith___at___00List_zip_spec__0___redArg(lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Solver_instBEqRow___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Solver_instBEqRow___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_instBEqRow___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Solver_instBEqRow = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_instBEqRow___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_at(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_Certificate_order_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_order(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00TensorEngine_Solver_evalR_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_evalR_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Solver_evalR_spec__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_evalR(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0_spec__1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_eval_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Solver_eval_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_eval(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_addTerm(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_normalize(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Solver_clean_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_clean(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_row___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_row___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_row(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_row___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Solver_combine___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_combine___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_combine___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_combine(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_combine___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dualBound(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dualBound___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_stepOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_stepOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_stepsOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_stepsOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_check(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_check___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_duplicate_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_duplicate_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_alternative_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_alternative_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_always_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_always_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_desideratum_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_desideratum_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_implicationOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_implicationOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningStep(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningReplay(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__0_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_leaf_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_leaf_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_split_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_split_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_infeasibleOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_infeasibleOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_lexLE(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_lexLE___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_searchTreeOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1___boxed(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0 = (const lean_object*)&lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchTreeOk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchTreeOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchHoldsAt___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchDisjOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchDisjOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_leavesLE(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_leavesLE___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchCheck(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Solver_dotQ___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Rat_mul___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Solver_dotQ___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_dotQ___closed__0_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Solver_dotQ___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_dotQ___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_dotQ___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dotQ(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_envValue_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1(uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_envValue(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_envelopeOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_envelopeOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pointAt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pointAt___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_boundOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_boundOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_boundOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_holdsAt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_holdsAt___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_disjOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_disjOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_leaf_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_leaf_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_empty_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_empty_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_split_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_split_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_emptyOk(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_emptyOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_proofOk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_proofOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_bndOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_bndOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_gaugeOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_gaugeOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_tradeoffOk(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_tradeoffOk___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_lexOk(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_lexOk___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pivotsOk(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pivotsOk___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_uniqueOk(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_uniqueOk___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dense(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dense___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dirR(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dirR___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_orbitFrom(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "y"};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace;
static const lean_string_object lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "x0"};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "x1"};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_lp;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_chain;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_gauged;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_split;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_branched;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "p"};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch;
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
if (lean_obj_tag(v_x_2_) == 0)
{
uint8_t v___x_3_; 
v___x_3_ = 1;
return v___x_3_;
}
else
{
uint8_t v___x_4_; 
v___x_4_ = 0;
return v___x_4_;
}
}
else
{
if (lean_obj_tag(v_x_2_) == 0)
{
uint8_t v___x_5_; 
v___x_5_ = 0;
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v_head_8_; lean_object* v_tail_9_; uint8_t v___y_11_; lean_object* v_fst_13_; lean_object* v_snd_14_; lean_object* v_fst_15_; lean_object* v_snd_16_; uint8_t v___x_17_; 
v_head_6_ = lean_ctor_get(v_x_1_, 0);
v_tail_7_ = lean_ctor_get(v_x_1_, 1);
v_head_8_ = lean_ctor_get(v_x_2_, 0);
v_tail_9_ = lean_ctor_get(v_x_2_, 1);
v_fst_13_ = lean_ctor_get(v_head_6_, 0);
v_snd_14_ = lean_ctor_get(v_head_6_, 1);
v_fst_15_ = lean_ctor_get(v_head_8_, 0);
v_snd_16_ = lean_ctor_get(v_head_8_, 1);
v___x_17_ = lean_nat_dec_eq(v_fst_13_, v_fst_15_);
if (v___x_17_ == 0)
{
v___y_11_ = v___x_17_;
goto v___jp_10_;
}
else
{
uint8_t v___x_18_; 
v___x_18_ = l_instDecidableEqRat_decEq(v_snd_14_, v_snd_16_);
v___y_11_ = v___x_18_;
goto v___jp_10_;
}
v___jp_10_:
{
if (v___y_11_ == 0)
{
return v___y_11_;
}
else
{
v_x_1_ = v_tail_7_;
v_x_2_ = v_tail_9_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0___boxed(lean_object* v_x_19_, lean_object* v_x_20_){
_start:
{
uint8_t v_res_21_; lean_object* v_r_22_; 
v_res_21_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v_x_19_, v_x_20_);
lean_dec(v_x_20_);
lean_dec(v_x_19_);
v_r_22_ = lean_box(v_res_21_);
return v_r_22_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq(lean_object* v_x_23_, lean_object* v_x_24_){
_start:
{
lean_object* v_form_25_; lean_object* v_bound_26_; lean_object* v_form_27_; lean_object* v_bound_28_; uint8_t v___x_29_; 
v_form_25_ = lean_ctor_get(v_x_23_, 0);
v_bound_26_ = lean_ctor_get(v_x_23_, 1);
v_form_27_ = lean_ctor_get(v_x_24_, 0);
v_bound_28_ = lean_ctor_get(v_x_24_, 1);
v___x_29_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v_form_25_, v_form_27_);
if (v___x_29_ == 0)
{
return v___x_29_;
}
else
{
uint8_t v___x_30_; 
v___x_30_ = l_instDecidableEqRat_decEq(v_bound_26_, v_bound_28_);
return v___x_30_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq___boxed(lean_object* v_x_31_, lean_object* v_x_32_){
_start:
{
uint8_t v_res_33_; lean_object* v_r_34_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq(v_x_31_, v_x_32_);
lean_dec_ref(v_x_32_);
lean_dec_ref(v_x_31_);
v_r_34_ = lean_box(v_res_33_);
return v_r_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_x_38_, lean_object* v_h__1_39_){
_start:
{
lean_object* v_form_40_; lean_object* v_bound_41_; lean_object* v_form_42_; lean_object* v_bound_43_; lean_object* v___x_44_; 
v_form_40_ = lean_ctor_get(v_x_37_, 0);
lean_inc(v_form_40_);
v_bound_41_ = lean_ctor_get(v_x_37_, 1);
lean_inc_ref(v_bound_41_);
lean_dec_ref(v_x_37_);
v_form_42_ = lean_ctor_get(v_x_38_, 0);
lean_inc(v_form_42_);
v_bound_43_ = lean_ctor_get(v_x_38_, 1);
lean_inc_ref(v_bound_43_);
lean_dec_ref(v_x_38_);
v___x_44_ = lean_apply_4(v_h__1_39_, v_form_40_, v_bound_41_, v_form_42_, v_bound_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter(lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_){
_start:
{
lean_object* v_form_50_; lean_object* v_bound_51_; lean_object* v_form_52_; lean_object* v_bound_53_; lean_object* v___x_54_; 
v_form_50_ = lean_ctor_get(v_x_46_, 0);
lean_inc(v_form_50_);
v_bound_51_ = lean_ctor_get(v_x_46_, 1);
lean_inc_ref(v_bound_51_);
lean_dec_ref(v_x_46_);
v_form_52_ = lean_ctor_get(v_x_47_, 0);
lean_inc(v_form_52_);
v_bound_53_ = lean_ctor_get(v_x_47_, 1);
lean_inc_ref(v_bound_53_);
lean_dec_ref(v_x_47_);
v___x_54_ = lean_apply_4(v_h__1_48_, v_form_50_, v_bound_51_, v_form_52_, v_bound_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter___boxed(lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_x_57_, lean_object* v_h__1_58_, lean_object* v_h__2_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_Check_0__TensorEngine_Solver_instBEqRow_beq_match__1_splitter(v_motive_55_, v_x_56_, v_x_57_, v_h__1_58_, v_h__2_59_);
lean_dec(v_h__2_59_);
return v_res_60_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0(lean_object* v_a_61_, lean_object* v_b_62_){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; uint8_t v___x_65_; 
v___x_63_ = lean_alloc_closure((void*)(l_instDecidableEqNat___boxed), 2, 0);
v___x_64_ = lean_alloc_closure((void*)(l_instDecidableEqRat___boxed), 2, 0);
v___x_65_ = l_instDecidableEqProd___redArg(v___x_63_, v___x_64_, v_a_61_, v_b_62_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0___boxed(lean_object* v_a_66_, lean_object* v_b_67_){
_start:
{
uint8_t v_res_68_; lean_object* v_r_69_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___lam__0(v_a_66_, v_b_67_);
v_r_69_ = lean_box(v_res_68_);
return v_r_69_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq(lean_object* v_x_71_, lean_object* v_x_72_){
_start:
{
lean_object* v_form_73_; lean_object* v_bound_74_; lean_object* v_form_75_; lean_object* v_bound_76_; lean_object* v___f_77_; uint8_t v___x_78_; 
v_form_73_ = lean_ctor_get(v_x_71_, 0);
lean_inc(v_form_73_);
v_bound_74_ = lean_ctor_get(v_x_71_, 1);
lean_inc_ref(v_bound_74_);
lean_dec_ref(v_x_71_);
v_form_75_ = lean_ctor_get(v_x_72_, 0);
lean_inc(v_form_75_);
v_bound_76_ = lean_ctor_get(v_x_72_, 1);
lean_inc_ref(v_bound_76_);
lean_dec_ref(v_x_72_);
v___f_77_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___closed__0));
v___x_78_ = l_instDecidableEqList___redArg(v___f_77_, v_form_73_, v_form_75_);
if (v___x_78_ == 0)
{
lean_dec_ref(v_bound_76_);
lean_dec_ref(v_bound_74_);
return v___x_78_;
}
else
{
uint8_t v___x_79_; 
v___x_79_ = l_instDecidableEqRat_decEq(v_bound_74_, v_bound_76_);
lean_dec_ref(v_bound_76_);
lean_dec_ref(v_bound_74_);
return v___x_79_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq___boxed(lean_object* v_x_80_, lean_object* v_x_81_){
_start:
{
uint8_t v_res_82_; lean_object* v_r_83_; 
v_res_82_ = lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq(v_x_80_, v_x_81_);
v_r_83_ = lean_box(v_res_82_);
return v_r_83_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow(lean_object* v_x_84_, lean_object* v_x_85_){
_start:
{
uint8_t v___x_86_; 
v___x_86_ = lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq(v_x_84_, v_x_85_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow___boxed(lean_object* v_x_87_, lean_object* v_x_88_){
_start:
{
uint8_t v_res_89_; lean_object* v_r_90_; 
v_res_89_ = lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow(v_x_87_, v_x_88_);
v_r_90_ = lean_box(v_res_89_);
return v_r_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = lean_unsigned_to_nat(0u);
v___x_92_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_91_);
return v___x_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_at(lean_object* v_c_93_, lean_object* v_i_94_){
_start:
{
lean_object* v_point_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v_point_95_ = lean_ctor_get(v_c_93_, 4);
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_97_ = l_List_getD___redArg(v_point_95_, v_i_94_, v___x_96_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed(lean_object* v_c_98_, lean_object* v_i_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_c_98_, v_i_99_);
lean_dec_ref(v_c_98_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_Certificate_order_spec__0(lean_object* v_a_101_, lean_object* v_a_102_){
_start:
{
if (lean_obj_tag(v_a_101_) == 0)
{
lean_object* v___x_103_; 
v___x_103_ = l_List_reverse___redArg(v_a_102_);
return v___x_103_;
}
else
{
lean_object* v_head_104_; lean_object* v_tail_105_; lean_object* v___x_107_; uint8_t v_isShared_108_; uint8_t v_isSharedCheck_114_; 
v_head_104_ = lean_ctor_get(v_a_101_, 0);
v_tail_105_ = lean_ctor_get(v_a_101_, 1);
v_isSharedCheck_114_ = !lean_is_exclusive(v_a_101_);
if (v_isSharedCheck_114_ == 0)
{
v___x_107_ = v_a_101_;
v_isShared_108_ = v_isSharedCheck_114_;
goto v_resetjp_106_;
}
else
{
lean_inc(v_tail_105_);
lean_inc(v_head_104_);
lean_dec(v_a_101_);
v___x_107_ = lean_box(0);
v_isShared_108_ = v_isSharedCheck_114_;
goto v_resetjp_106_;
}
v_resetjp_106_:
{
lean_object* v_target_109_; lean_object* v___x_111_; 
v_target_109_ = lean_ctor_get(v_head_104_, 0);
lean_inc(v_target_109_);
lean_dec(v_head_104_);
if (v_isShared_108_ == 0)
{
lean_ctor_set(v___x_107_, 1, v_a_102_);
lean_ctor_set(v___x_107_, 0, v_target_109_);
v___x_111_ = v___x_107_;
goto v_reusejp_110_;
}
else
{
lean_object* v_reuseFailAlloc_113_; 
v_reuseFailAlloc_113_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_113_, 0, v_target_109_);
lean_ctor_set(v_reuseFailAlloc_113_, 1, v_a_102_);
v___x_111_ = v_reuseFailAlloc_113_;
goto v_reusejp_110_;
}
v_reusejp_110_:
{
v_a_101_ = v_tail_105_;
v_a_102_ = v___x_111_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Certificate_order(lean_object* v_c_115_){
_start:
{
lean_object* v_steps_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v_steps_116_ = lean_ctor_get(v_c_115_, 5);
lean_inc(v_steps_116_);
lean_dec_ref(v_c_115_);
v___x_117_ = lean_box(0);
v___x_118_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_Certificate_order_spec__0(v_steps_116_, v___x_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0(lean_object* v_a_119_){
_start:
{
lean_object* v___f_120_; 
v___f_120_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_120_, 0, v_a_119_);
return v___f_120_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00TensorEngine_Solver_evalR_spec__0(lean_object* v_a_121_){
_start:
{
lean_object* v___f_122_; 
v___f_122_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_122_, 0, v_a_121_);
return v___f_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_evalR_spec__1(lean_object* v_x_123_, lean_object* v_a_124_, lean_object* v_a_125_){
_start:
{
if (lean_obj_tag(v_a_124_) == 0)
{
lean_object* v___x_126_; 
lean_dec(v_x_123_);
v___x_126_ = l_List_reverse___redArg(v_a_125_);
return v___x_126_;
}
else
{
lean_object* v_head_127_; lean_object* v_tail_128_; lean_object* v___x_130_; uint8_t v_isShared_131_; uint8_t v_isSharedCheck_141_; 
v_head_127_ = lean_ctor_get(v_a_124_, 0);
v_tail_128_ = lean_ctor_get(v_a_124_, 1);
v_isSharedCheck_141_ = !lean_is_exclusive(v_a_124_);
if (v_isSharedCheck_141_ == 0)
{
v___x_130_ = v_a_124_;
v_isShared_131_ = v_isSharedCheck_141_;
goto v_resetjp_129_;
}
else
{
lean_inc(v_tail_128_);
lean_inc(v_head_127_);
lean_dec(v_a_124_);
v___x_130_ = lean_box(0);
v_isShared_131_ = v_isSharedCheck_141_;
goto v_resetjp_129_;
}
v_resetjp_129_:
{
lean_object* v_fst_132_; lean_object* v_snd_133_; lean_object* v___f_134_; lean_object* v___x_135_; lean_object* v___f_136_; lean_object* v___x_138_; 
v_fst_132_ = lean_ctor_get(v_head_127_, 0);
lean_inc(v_fst_132_);
v_snd_133_ = lean_ctor_get(v_head_127_, 1);
lean_inc(v_snd_133_);
lean_dec(v_head_127_);
v___f_134_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_134_, 0, v_snd_133_);
lean_inc(v_x_123_);
v___x_135_ = lean_apply_1(v_x_123_, v_fst_132_);
v___f_136_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_136_, 0, v___f_134_);
lean_closure_set(v___f_136_, 1, v___x_135_);
if (v_isShared_131_ == 0)
{
lean_ctor_set(v___x_130_, 1, v_a_125_);
lean_ctor_set(v___x_130_, 0, v___f_136_);
v___x_138_ = v___x_130_;
goto v_reusejp_137_;
}
else
{
lean_object* v_reuseFailAlloc_140_; 
v_reuseFailAlloc_140_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_140_, 0, v___f_136_);
lean_ctor_set(v_reuseFailAlloc_140_, 1, v_a_125_);
v___x_138_ = v_reuseFailAlloc_140_;
goto v_reusejp_137_;
}
v_reusejp_137_:
{
v_a_124_ = v_tail_128_;
v_a_125_ = v___x_138_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3(lean_object* v_init_142_, lean_object* v_x_143_){
_start:
{
if (lean_obj_tag(v_x_143_) == 0)
{
lean_inc(v_init_142_);
return v_init_142_;
}
else
{
lean_object* v_head_144_; lean_object* v_tail_145_; lean_object* v___x_146_; lean_object* v___f_147_; 
v_head_144_ = lean_ctor_get(v_x_143_, 0);
lean_inc(v_head_144_);
v_tail_145_ = lean_ctor_get(v_x_143_, 1);
lean_inc(v_tail_145_);
lean_dec_ref_known(v_x_143_, 2);
v___x_146_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3(v_init_142_, v_tail_145_);
v___f_147_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_147_, 0, v_head_144_);
lean_closure_set(v___f_147_, 1, v___x_146_);
return v___f_147_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3___boxed(lean_object* v_init_148_, lean_object* v_x_149_){
_start:
{
lean_object* v_res_150_; 
v_res_150_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3(v_init_148_, v_x_149_);
lean_dec(v_init_148_);
return v_res_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Solver_evalR_spec__2(lean_object* v_l_151_){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_152_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_153_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_evalR_spec__2_spec__3(v___x_152_, v_l_151_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_evalR(lean_object* v_f_154_, lean_object* v_x_155_){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
v___x_156_ = lean_box(0);
v___x_157_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_evalR_spec__1(v_x_155_, v_f_154_, v___x_156_);
v___x_158_ = lp_TensorEngine_List_sum___at___00TensorEngine_Solver_evalR_spec__2(v___x_157_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0_spec__1(lean_object* v_a_159_){
_start:
{
lean_inc_ref(v_a_159_);
return v_a_159_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0_spec__1___boxed(lean_object* v_a_160_){
_start:
{
lean_object* v_res_161_; 
v_res_161_ = lp_TensorEngine_Rat_cast___at___00Rat_cast___at___00Rat_cast___at___00TensorEngine_Solver_evalR_spec__0_spec__0_spec__1(v_a_160_);
lean_dec_ref(v_a_160_);
return v_res_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_eval_spec__0(lean_object* v_x_162_, lean_object* v_a_163_, lean_object* v_a_164_){
_start:
{
if (lean_obj_tag(v_a_163_) == 0)
{
lean_object* v___x_165_; 
lean_dec_ref(v_x_162_);
v___x_165_ = l_List_reverse___redArg(v_a_164_);
return v___x_165_;
}
else
{
lean_object* v_head_166_; lean_object* v_tail_167_; lean_object* v___x_169_; uint8_t v_isShared_170_; uint8_t v_isSharedCheck_179_; 
v_head_166_ = lean_ctor_get(v_a_163_, 0);
v_tail_167_ = lean_ctor_get(v_a_163_, 1);
v_isSharedCheck_179_ = !lean_is_exclusive(v_a_163_);
if (v_isSharedCheck_179_ == 0)
{
v___x_169_ = v_a_163_;
v_isShared_170_ = v_isSharedCheck_179_;
goto v_resetjp_168_;
}
else
{
lean_inc(v_tail_167_);
lean_inc(v_head_166_);
lean_dec(v_a_163_);
v___x_169_ = lean_box(0);
v_isShared_170_ = v_isSharedCheck_179_;
goto v_resetjp_168_;
}
v_resetjp_168_:
{
lean_object* v_fst_171_; lean_object* v_snd_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_176_; 
v_fst_171_ = lean_ctor_get(v_head_166_, 0);
lean_inc(v_fst_171_);
v_snd_172_ = lean_ctor_get(v_head_166_, 1);
lean_inc(v_snd_172_);
lean_dec(v_head_166_);
lean_inc_ref(v_x_162_);
v___x_173_ = lean_apply_1(v_x_162_, v_fst_171_);
v___x_174_ = l_Rat_mul(v_snd_172_, v___x_173_);
lean_dec(v_snd_172_);
if (v_isShared_170_ == 0)
{
lean_ctor_set(v___x_169_, 1, v_a_164_);
lean_ctor_set(v___x_169_, 0, v___x_174_);
v___x_176_ = v___x_169_;
goto v_reusejp_175_;
}
else
{
lean_object* v_reuseFailAlloc_178_; 
v_reuseFailAlloc_178_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_178_, 0, v___x_174_);
lean_ctor_set(v_reuseFailAlloc_178_, 1, v_a_164_);
v___x_176_ = v_reuseFailAlloc_178_;
goto v_reusejp_175_;
}
v_reusejp_175_:
{
v_a_163_ = v_tail_167_;
v_a_164_ = v___x_176_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1(lean_object* v_init_180_, lean_object* v_x_181_){
_start:
{
if (lean_obj_tag(v_x_181_) == 0)
{
lean_inc_ref(v_init_180_);
return v_init_180_;
}
else
{
lean_object* v_head_182_; lean_object* v_tail_183_; lean_object* v___x_184_; lean_object* v___x_185_; 
v_head_182_ = lean_ctor_get(v_x_181_, 0);
lean_inc(v_head_182_);
v_tail_183_ = lean_ctor_get(v_x_181_, 1);
lean_inc(v_tail_183_);
lean_dec_ref_known(v_x_181_, 2);
v___x_184_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1(v_init_180_, v_tail_183_);
v___x_185_ = l_Rat_add(v_head_182_, v___x_184_);
return v___x_185_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1___boxed(lean_object* v_init_186_, lean_object* v_x_187_){
_start:
{
lean_object* v_res_188_; 
v_res_188_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1(v_init_186_, v_x_187_);
lean_dec_ref(v_init_186_);
return v_res_188_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_sum___at___00TensorEngine_Solver_eval_spec__1(lean_object* v_l_189_){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_191_ = lp_TensorEngine_List_foldr___at___00List_sum___at___00TensorEngine_Solver_eval_spec__1_spec__1(v___x_190_, v_l_189_);
return v___x_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_eval(lean_object* v_f_192_, lean_object* v_x_193_){
_start:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_194_ = lean_box(0);
v___x_195_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_eval_spec__0(v_x_193_, v_f_192_, v___x_194_);
v___x_196_ = lp_TensorEngine_List_sum___at___00TensorEngine_Solver_eval_spec__1(v___x_195_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_addTerm(lean_object* v_e_197_, lean_object* v_x_198_){
_start:
{
if (lean_obj_tag(v_x_198_) == 0)
{
lean_object* v___x_199_; 
v___x_199_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_199_, 0, v_e_197_);
lean_ctor_set(v___x_199_, 1, v_x_198_);
return v___x_199_;
}
else
{
lean_object* v_head_200_; lean_object* v_tail_201_; lean_object* v___x_203_; uint8_t v_isShared_204_; uint8_t v_isSharedCheck_227_; 
v_head_200_ = lean_ctor_get(v_x_198_, 0);
v_tail_201_ = lean_ctor_get(v_x_198_, 1);
v_isSharedCheck_227_ = !lean_is_exclusive(v_x_198_);
if (v_isSharedCheck_227_ == 0)
{
v___x_203_ = v_x_198_;
v_isShared_204_ = v_isSharedCheck_227_;
goto v_resetjp_202_;
}
else
{
lean_inc(v_tail_201_);
lean_inc(v_head_200_);
lean_dec(v_x_198_);
v___x_203_ = lean_box(0);
v_isShared_204_ = v_isSharedCheck_227_;
goto v_resetjp_202_;
}
v_resetjp_202_:
{
lean_object* v_fst_205_; lean_object* v_snd_206_; lean_object* v_fst_207_; lean_object* v_snd_208_; uint8_t v___x_209_; 
v_fst_205_ = lean_ctor_get(v_head_200_, 0);
v_snd_206_ = lean_ctor_get(v_head_200_, 1);
v_fst_207_ = lean_ctor_get(v_e_197_, 0);
v_snd_208_ = lean_ctor_get(v_e_197_, 1);
v___x_209_ = lean_nat_dec_eq(v_fst_205_, v_fst_207_);
if (v___x_209_ == 0)
{
lean_object* v___x_210_; lean_object* v___x_212_; 
v___x_210_ = lp_TensorEngine_TensorEngine_Solver_addTerm(v_e_197_, v_tail_201_);
if (v_isShared_204_ == 0)
{
lean_ctor_set(v___x_203_, 1, v___x_210_);
v___x_212_ = v___x_203_;
goto v_reusejp_211_;
}
else
{
lean_object* v_reuseFailAlloc_213_; 
v_reuseFailAlloc_213_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_213_, 0, v_head_200_);
lean_ctor_set(v_reuseFailAlloc_213_, 1, v___x_210_);
v___x_212_ = v_reuseFailAlloc_213_;
goto v_reusejp_211_;
}
v_reusejp_211_:
{
return v___x_212_;
}
}
else
{
lean_object* v___x_215_; uint8_t v_isShared_216_; uint8_t v_isSharedCheck_224_; 
lean_inc(v_snd_208_);
lean_inc(v_snd_206_);
lean_inc(v_fst_205_);
lean_dec(v_head_200_);
v_isSharedCheck_224_ = !lean_is_exclusive(v_e_197_);
if (v_isSharedCheck_224_ == 0)
{
lean_object* v_unused_225_; lean_object* v_unused_226_; 
v_unused_225_ = lean_ctor_get(v_e_197_, 1);
lean_dec(v_unused_225_);
v_unused_226_ = lean_ctor_get(v_e_197_, 0);
lean_dec(v_unused_226_);
v___x_215_ = v_e_197_;
v_isShared_216_ = v_isSharedCheck_224_;
goto v_resetjp_214_;
}
else
{
lean_dec(v_e_197_);
v___x_215_ = lean_box(0);
v_isShared_216_ = v_isSharedCheck_224_;
goto v_resetjp_214_;
}
v_resetjp_214_:
{
lean_object* v___x_217_; lean_object* v___x_219_; 
v___x_217_ = l_Rat_add(v_snd_206_, v_snd_208_);
if (v_isShared_216_ == 0)
{
lean_ctor_set(v___x_215_, 1, v___x_217_);
lean_ctor_set(v___x_215_, 0, v_fst_205_);
v___x_219_ = v___x_215_;
goto v_reusejp_218_;
}
else
{
lean_object* v_reuseFailAlloc_223_; 
v_reuseFailAlloc_223_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_223_, 0, v_fst_205_);
lean_ctor_set(v_reuseFailAlloc_223_, 1, v___x_217_);
v___x_219_ = v_reuseFailAlloc_223_;
goto v_reusejp_218_;
}
v_reusejp_218_:
{
lean_object* v___x_221_; 
if (v_isShared_204_ == 0)
{
lean_ctor_set(v___x_203_, 0, v___x_219_);
v___x_221_ = v___x_203_;
goto v_reusejp_220_;
}
else
{
lean_object* v_reuseFailAlloc_222_; 
v_reuseFailAlloc_222_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_222_, 0, v___x_219_);
lean_ctor_set(v_reuseFailAlloc_222_, 1, v_tail_201_);
v___x_221_ = v_reuseFailAlloc_222_;
goto v_reusejp_220_;
}
v_reusejp_220_:
{
return v___x_221_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0(lean_object* v_as_228_, size_t v_i_229_, size_t v_stop_230_, lean_object* v_b_231_){
_start:
{
uint8_t v___x_232_; 
v___x_232_ = lean_usize_dec_eq(v_i_229_, v_stop_230_);
if (v___x_232_ == 0)
{
size_t v___x_233_; size_t v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; 
v___x_233_ = ((size_t)1ULL);
v___x_234_ = lean_usize_sub(v_i_229_, v___x_233_);
v___x_235_ = lean_array_uget_borrowed(v_as_228_, v___x_234_);
lean_inc(v___x_235_);
v___x_236_ = lp_TensorEngine_TensorEngine_Solver_addTerm(v___x_235_, v_b_231_);
v_i_229_ = v___x_234_;
v_b_231_ = v___x_236_;
goto _start;
}
else
{
return v_b_231_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0___boxed(lean_object* v_as_238_, lean_object* v_i_239_, lean_object* v_stop_240_, lean_object* v_b_241_){
_start:
{
size_t v_i_boxed_242_; size_t v_stop_boxed_243_; lean_object* v_res_244_; 
v_i_boxed_242_ = lean_unbox_usize(v_i_239_);
lean_dec(v_i_239_);
v_stop_boxed_243_ = lean_unbox_usize(v_stop_240_);
lean_dec(v_stop_240_);
v_res_244_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0(v_as_238_, v_i_boxed_242_, v_stop_boxed_243_, v_b_241_);
lean_dec_ref(v_as_238_);
return v_res_244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0(lean_object* v_init_245_, lean_object* v_l_246_){
_start:
{
lean_object* v___x_247_; lean_object* v___x_248_; lean_object* v___x_249_; uint8_t v___x_250_; 
v___x_247_ = lean_array_mk(v_l_246_);
v___x_248_ = lean_array_get_size(v___x_247_);
v___x_249_ = lean_unsigned_to_nat(0u);
v___x_250_ = lean_nat_dec_lt(v___x_249_, v___x_248_);
if (v___x_250_ == 0)
{
lean_dec_ref(v___x_247_);
return v_init_245_;
}
else
{
size_t v___x_251_; size_t v___x_252_; lean_object* v___x_253_; 
v___x_251_ = lean_usize_of_nat(v___x_248_);
v___x_252_ = ((size_t)0ULL);
v___x_253_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0_spec__0(v___x_247_, v___x_251_, v___x_252_, v_init_245_);
lean_dec_ref(v___x_247_);
return v___x_253_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_normalize(lean_object* v_f_254_){
_start:
{
lean_object* v___x_255_; lean_object* v___x_256_; 
v___x_255_ = lean_box(0);
v___x_256_ = lp_TensorEngine_List_foldrTR___at___00TensorEngine_Solver_normalize_spec__0(v___x_255_, v_f_254_);
return v___x_256_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Solver_clean_spec__0(lean_object* v_a_257_, lean_object* v_a_258_){
_start:
{
if (lean_obj_tag(v_a_257_) == 0)
{
lean_object* v___x_259_; 
v___x_259_ = l_List_reverse___redArg(v_a_258_);
return v___x_259_;
}
else
{
lean_object* v_head_260_; lean_object* v_tail_261_; lean_object* v___x_263_; uint8_t v_isShared_264_; uint8_t v_isSharedCheck_273_; 
v_head_260_ = lean_ctor_get(v_a_257_, 0);
v_tail_261_ = lean_ctor_get(v_a_257_, 1);
v_isSharedCheck_273_ = !lean_is_exclusive(v_a_257_);
if (v_isSharedCheck_273_ == 0)
{
v___x_263_ = v_a_257_;
v_isShared_264_ = v_isSharedCheck_273_;
goto v_resetjp_262_;
}
else
{
lean_inc(v_tail_261_);
lean_inc(v_head_260_);
lean_dec(v_a_257_);
v___x_263_ = lean_box(0);
v_isShared_264_ = v_isSharedCheck_273_;
goto v_resetjp_262_;
}
v_resetjp_262_:
{
lean_object* v_snd_265_; lean_object* v___x_266_; uint8_t v___x_267_; 
v_snd_265_ = lean_ctor_get(v_head_260_, 1);
v___x_266_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_267_ = l_instDecidableEqRat_decEq(v_snd_265_, v___x_266_);
if (v___x_267_ == 0)
{
lean_object* v___x_269_; 
if (v_isShared_264_ == 0)
{
lean_ctor_set(v___x_263_, 1, v_a_258_);
v___x_269_ = v___x_263_;
goto v_reusejp_268_;
}
else
{
lean_object* v_reuseFailAlloc_271_; 
v_reuseFailAlloc_271_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_271_, 0, v_head_260_);
lean_ctor_set(v_reuseFailAlloc_271_, 1, v_a_258_);
v___x_269_ = v_reuseFailAlloc_271_;
goto v_reusejp_268_;
}
v_reusejp_268_:
{
v_a_257_ = v_tail_261_;
v_a_258_ = v___x_269_;
goto _start;
}
}
else
{
lean_del_object(v___x_263_);
lean_dec(v_head_260_);
v_a_257_ = v_tail_261_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_clean(lean_object* v_f_274_){
_start:
{
lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; 
v___x_275_ = lp_TensorEngine_TensorEngine_Solver_normalize(v_f_274_);
v___x_276_ = lean_box(0);
v___x_277_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Solver_clean_spec__0(v___x_275_, v___x_276_);
return v___x_277_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_row___closed__0(void){
_start:
{
lean_object* v___x_278_; lean_object* v___x_279_; lean_object* v___x_280_; 
v___x_278_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_279_ = lean_box(0);
v___x_280_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_280_, 0, v___x_279_);
lean_ctor_set(v___x_280_, 1, v___x_278_);
return v___x_280_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_row(lean_object* v_rows_281_, lean_object* v_r_282_){
_start:
{
lean_object* v___x_283_; lean_object* v___x_284_; 
v___x_283_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_row___closed__0, &lp_TensorEngine_TensorEngine_Solver_row___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_row___closed__0);
v___x_284_ = l_List_getD___redArg(v_rows_281_, v_r_282_, v___x_283_);
return v___x_284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_row___boxed(lean_object* v_rows_285_, lean_object* v_r_286_){
_start:
{
lean_object* v_res_287_; 
v_res_287_ = lp_TensorEngine_TensorEngine_Solver_row(v_rows_285_, v_r_286_);
lean_dec(v_rows_285_);
return v_res_287_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0(lean_object* v_d_288_, lean_object* v_a_289_, lean_object* v_a_290_){
_start:
{
if (lean_obj_tag(v_a_289_) == 0)
{
lean_object* v___x_291_; 
v___x_291_ = l_List_reverse___redArg(v_a_290_);
return v___x_291_;
}
else
{
lean_object* v_head_292_; lean_object* v_tail_293_; lean_object* v___x_295_; uint8_t v_isShared_296_; uint8_t v_isSharedCheck_312_; 
v_head_292_ = lean_ctor_get(v_a_289_, 0);
v_tail_293_ = lean_ctor_get(v_a_289_, 1);
v_isSharedCheck_312_ = !lean_is_exclusive(v_a_289_);
if (v_isSharedCheck_312_ == 0)
{
v___x_295_ = v_a_289_;
v_isShared_296_ = v_isSharedCheck_312_;
goto v_resetjp_294_;
}
else
{
lean_inc(v_tail_293_);
lean_inc(v_head_292_);
lean_dec(v_a_289_);
v___x_295_ = lean_box(0);
v_isShared_296_ = v_isSharedCheck_312_;
goto v_resetjp_294_;
}
v_resetjp_294_:
{
lean_object* v_fst_297_; lean_object* v_snd_298_; lean_object* v___x_300_; uint8_t v_isShared_301_; uint8_t v_isSharedCheck_311_; 
v_fst_297_ = lean_ctor_get(v_head_292_, 0);
v_snd_298_ = lean_ctor_get(v_head_292_, 1);
v_isSharedCheck_311_ = !lean_is_exclusive(v_head_292_);
if (v_isSharedCheck_311_ == 0)
{
v___x_300_ = v_head_292_;
v_isShared_301_ = v_isSharedCheck_311_;
goto v_resetjp_299_;
}
else
{
lean_inc(v_snd_298_);
lean_inc(v_fst_297_);
lean_dec(v_head_292_);
v___x_300_ = lean_box(0);
v_isShared_301_ = v_isSharedCheck_311_;
goto v_resetjp_299_;
}
v_resetjp_299_:
{
lean_object* v_snd_302_; lean_object* v___x_303_; lean_object* v___x_305_; 
v_snd_302_ = lean_ctor_get(v_d_288_, 1);
v___x_303_ = l_Rat_mul(v_snd_302_, v_snd_298_);
if (v_isShared_301_ == 0)
{
lean_ctor_set(v___x_300_, 1, v___x_303_);
v___x_305_ = v___x_300_;
goto v_reusejp_304_;
}
else
{
lean_object* v_reuseFailAlloc_310_; 
v_reuseFailAlloc_310_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_310_, 0, v_fst_297_);
lean_ctor_set(v_reuseFailAlloc_310_, 1, v___x_303_);
v___x_305_ = v_reuseFailAlloc_310_;
goto v_reusejp_304_;
}
v_reusejp_304_:
{
lean_object* v___x_307_; 
if (v_isShared_296_ == 0)
{
lean_ctor_set(v___x_295_, 1, v_a_290_);
lean_ctor_set(v___x_295_, 0, v___x_305_);
v___x_307_ = v___x_295_;
goto v_reusejp_306_;
}
else
{
lean_object* v_reuseFailAlloc_309_; 
v_reuseFailAlloc_309_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_309_, 0, v___x_305_);
lean_ctor_set(v_reuseFailAlloc_309_, 1, v_a_290_);
v___x_307_ = v_reuseFailAlloc_309_;
goto v_reusejp_306_;
}
v_reusejp_306_:
{
v_a_289_ = v_tail_293_;
v_a_290_ = v___x_307_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0___boxed(lean_object* v_d_313_, lean_object* v_a_314_, lean_object* v_a_315_){
_start:
{
lean_object* v_res_316_; 
v_res_316_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0(v_d_313_, v_a_314_, v_a_315_);
lean_dec_ref(v_d_313_);
return v_res_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1(lean_object* v_rows_317_, lean_object* v_a_318_, lean_object* v_a_319_){
_start:
{
if (lean_obj_tag(v_a_318_) == 0)
{
lean_object* v___x_320_; 
v___x_320_ = lean_array_to_list(v_a_319_);
return v___x_320_;
}
else
{
lean_object* v_head_321_; lean_object* v_tail_322_; lean_object* v_fst_323_; lean_object* v___x_324_; lean_object* v_form_325_; lean_object* v___x_326_; lean_object* v___x_327_; lean_object* v___x_328_; 
v_head_321_ = lean_ctor_get(v_a_318_, 0);
lean_inc(v_head_321_);
v_tail_322_ = lean_ctor_get(v_a_318_, 1);
lean_inc(v_tail_322_);
lean_dec_ref_known(v_a_318_, 2);
v_fst_323_ = lean_ctor_get(v_head_321_, 0);
lean_inc(v_fst_323_);
v___x_324_ = lp_TensorEngine_TensorEngine_Solver_row(v_rows_317_, v_fst_323_);
v_form_325_ = lean_ctor_get(v___x_324_, 0);
lean_inc(v_form_325_);
lean_dec_ref(v___x_324_);
v___x_326_ = lean_box(0);
v___x_327_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_combine_spec__0(v_head_321_, v_form_325_, v___x_326_);
lean_dec(v_head_321_);
v___x_328_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_319_, v___x_327_);
v_a_318_ = v_tail_322_;
v_a_319_ = v___x_328_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1___boxed(lean_object* v_rows_330_, lean_object* v_a_331_, lean_object* v_a_332_){
_start:
{
lean_object* v_res_333_; 
v_res_333_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1(v_rows_330_, v_a_331_, v_a_332_);
lean_dec(v_rows_330_);
return v_res_333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_combine(lean_object* v_rows_336_, lean_object* v_dual_337_){
_start:
{
lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_338_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_combine___closed__0));
v___x_339_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Solver_combine_spec__1(v_rows_336_, v_dual_337_, v___x_338_);
return v___x_339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_combine___boxed(lean_object* v_rows_340_, lean_object* v_dual_341_){
_start:
{
lean_object* v_res_342_; 
v_res_342_ = lp_TensorEngine_TensorEngine_Solver_combine(v_rows_340_, v_dual_341_);
lean_dec(v_rows_340_);
return v_res_342_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0(lean_object* v_rows_343_, lean_object* v_a_344_, lean_object* v_a_345_){
_start:
{
if (lean_obj_tag(v_a_344_) == 0)
{
lean_object* v___x_346_; 
v___x_346_ = l_List_reverse___redArg(v_a_345_);
return v___x_346_;
}
else
{
lean_object* v_head_347_; lean_object* v_tail_348_; lean_object* v___x_350_; uint8_t v_isShared_351_; uint8_t v_isSharedCheck_361_; 
v_head_347_ = lean_ctor_get(v_a_344_, 0);
v_tail_348_ = lean_ctor_get(v_a_344_, 1);
v_isSharedCheck_361_ = !lean_is_exclusive(v_a_344_);
if (v_isSharedCheck_361_ == 0)
{
v___x_350_ = v_a_344_;
v_isShared_351_ = v_isSharedCheck_361_;
goto v_resetjp_349_;
}
else
{
lean_inc(v_tail_348_);
lean_inc(v_head_347_);
lean_dec(v_a_344_);
v___x_350_ = lean_box(0);
v_isShared_351_ = v_isSharedCheck_361_;
goto v_resetjp_349_;
}
v_resetjp_349_:
{
lean_object* v_fst_352_; lean_object* v_snd_353_; lean_object* v___x_354_; lean_object* v_bound_355_; lean_object* v___x_356_; lean_object* v___x_358_; 
v_fst_352_ = lean_ctor_get(v_head_347_, 0);
lean_inc(v_fst_352_);
v_snd_353_ = lean_ctor_get(v_head_347_, 1);
lean_inc(v_snd_353_);
lean_dec(v_head_347_);
v___x_354_ = lp_TensorEngine_TensorEngine_Solver_row(v_rows_343_, v_fst_352_);
v_bound_355_ = lean_ctor_get(v___x_354_, 1);
lean_inc_ref(v_bound_355_);
lean_dec_ref(v___x_354_);
v___x_356_ = l_Rat_mul(v_snd_353_, v_bound_355_);
lean_dec(v_snd_353_);
if (v_isShared_351_ == 0)
{
lean_ctor_set(v___x_350_, 1, v_a_345_);
lean_ctor_set(v___x_350_, 0, v___x_356_);
v___x_358_ = v___x_350_;
goto v_reusejp_357_;
}
else
{
lean_object* v_reuseFailAlloc_360_; 
v_reuseFailAlloc_360_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_360_, 0, v___x_356_);
lean_ctor_set(v_reuseFailAlloc_360_, 1, v_a_345_);
v___x_358_ = v_reuseFailAlloc_360_;
goto v_reusejp_357_;
}
v_reusejp_357_:
{
v_a_344_ = v_tail_348_;
v_a_345_ = v___x_358_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0___boxed(lean_object* v_rows_362_, lean_object* v_a_363_, lean_object* v_a_364_){
_start:
{
lean_object* v_res_365_; 
v_res_365_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0(v_rows_362_, v_a_363_, v_a_364_);
lean_dec(v_rows_362_);
return v_res_365_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dualBound(lean_object* v_rows_366_, lean_object* v_dual_367_){
_start:
{
lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; 
v___x_368_ = lean_box(0);
v___x_369_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dualBound_spec__0(v_rows_366_, v_dual_367_, v___x_368_);
v___x_370_ = lp_TensorEngine_List_sum___at___00TensorEngine_Solver_eval_spec__1(v___x_369_);
return v___x_370_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dualBound___boxed(lean_object* v_rows_371_, lean_object* v_dual_372_){
_start:
{
lean_object* v_res_373_; 
v_res_373_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v_rows_371_, v_dual_372_);
lean_dec(v_rows_371_);
return v_res_373_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(lean_object* v_fixed_374_, lean_object* v_x_375_){
_start:
{
if (lean_obj_tag(v_x_375_) == 0)
{
uint8_t v___x_376_; 
v___x_376_ = 1;
return v___x_376_;
}
else
{
lean_object* v_head_377_; lean_object* v_tail_378_; uint8_t v___y_380_; lean_object* v_fst_382_; lean_object* v_snd_383_; uint8_t v___x_384_; 
v_head_377_ = lean_ctor_get(v_x_375_, 0);
v_tail_378_ = lean_ctor_get(v_x_375_, 1);
v_fst_382_ = lean_ctor_get(v_head_377_, 0);
v_snd_383_ = lean_ctor_get(v_head_377_, 1);
v___x_384_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_fst_382_, v_fixed_374_);
if (v___x_384_ == 0)
{
lean_object* v___x_385_; uint8_t v___x_386_; 
v___x_385_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_386_ = l_instDecidableEqRat_decEq(v_snd_383_, v___x_385_);
v___y_380_ = v___x_386_;
goto v___jp_379_;
}
else
{
v___y_380_ = v___x_384_;
goto v___jp_379_;
}
v___jp_379_:
{
if (v___y_380_ == 0)
{
return v___y_380_;
}
else
{
v_x_375_ = v_tail_378_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1___boxed(lean_object* v_fixed_387_, lean_object* v_x_388_){
_start:
{
uint8_t v_res_389_; lean_object* v_r_390_; 
v_res_389_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(v_fixed_387_, v_x_388_);
lean_dec(v_x_388_);
lean_dec(v_fixed_387_);
v_r_390_ = lean_box(v_res_389_);
return v_r_390_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(lean_object* v_x_391_){
_start:
{
if (lean_obj_tag(v_x_391_) == 0)
{
uint8_t v___x_392_; 
v___x_392_ = 1;
return v___x_392_;
}
else
{
lean_object* v_head_393_; lean_object* v_tail_394_; lean_object* v_snd_395_; lean_object* v___x_396_; uint8_t v___x_397_; 
v_head_393_ = lean_ctor_get(v_x_391_, 0);
lean_inc(v_head_393_);
v_tail_394_ = lean_ctor_get(v_x_391_, 1);
lean_inc(v_tail_394_);
lean_dec_ref_known(v_x_391_, 2);
v_snd_395_ = lean_ctor_get(v_head_393_, 1);
lean_inc(v_snd_395_);
lean_dec(v_head_393_);
v___x_396_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_397_ = l_Rat_instDecidableLe(v___x_396_, v_snd_395_);
if (v___x_397_ == 0)
{
lean_dec(v_tail_394_);
return v___x_397_;
}
else
{
v_x_391_ = v_tail_394_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0___boxed(lean_object* v_x_399_){
_start:
{
uint8_t v_res_400_; lean_object* v_r_401_; 
v_res_400_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_x_399_);
v_r_401_ = lean_box(v_res_400_);
return v_r_401_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0(void){
_start:
{
lean_object* v___x_402_; lean_object* v___x_403_; 
v___x_402_ = lean_unsigned_to_nat(1u);
v___x_403_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_402_);
return v___x_403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1(void){
_start:
{
lean_object* v___x_404_; lean_object* v___x_405_; 
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_405_ = l_Rat_neg(v___x_404_);
return v___x_405_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_stepOk(lean_object* v_rows_406_, lean_object* v_fixed_407_, lean_object* v_x_408_, lean_object* v_s_409_){
_start:
{
lean_object* v_target_410_; lean_object* v_dual_411_; lean_object* v___x_413_; uint8_t v_isShared_414_; uint8_t v_isSharedCheck_433_; 
v_target_410_ = lean_ctor_get(v_s_409_, 0);
v_dual_411_ = lean_ctor_get(v_s_409_, 1);
v_isSharedCheck_433_ = !lean_is_exclusive(v_s_409_);
if (v_isSharedCheck_433_ == 0)
{
v___x_413_ = v_s_409_;
v_isShared_414_ = v_isSharedCheck_433_;
goto v_resetjp_412_;
}
else
{
lean_inc(v_dual_411_);
lean_inc(v_target_410_);
lean_dec(v_s_409_);
v___x_413_ = lean_box(0);
v_isShared_414_ = v_isSharedCheck_433_;
goto v_resetjp_412_;
}
v_resetjp_412_:
{
lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_418_; 
lean_inc(v_dual_411_);
v___x_415_ = lp_TensorEngine_TensorEngine_Solver_combine(v_rows_406_, v_dual_411_);
v___x_416_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1);
lean_inc(v_target_410_);
if (v_isShared_414_ == 0)
{
lean_ctor_set(v___x_413_, 1, v___x_416_);
v___x_418_ = v___x_413_;
goto v_reusejp_417_;
}
else
{
lean_object* v_reuseFailAlloc_432_; 
v_reuseFailAlloc_432_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_432_, 0, v_target_410_);
lean_ctor_set(v_reuseFailAlloc_432_, 1, v___x_416_);
v___x_418_ = v_reuseFailAlloc_432_;
goto v_reusejp_417_;
}
v_reusejp_417_:
{
lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v_f_422_; uint8_t v___y_424_; uint8_t v___x_430_; 
v___x_419_ = lean_box(0);
v___x_420_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_420_, 0, v___x_418_);
lean_ctor_set(v___x_420_, 1, v___x_419_);
v___x_421_ = l_List_appendTR___redArg(v___x_415_, v___x_420_);
v_f_422_ = lp_TensorEngine_TensorEngine_Solver_normalize(v___x_421_);
lean_inc(v_dual_411_);
v___x_430_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_dual_411_);
if (v___x_430_ == 0)
{
v___y_424_ = v___x_430_;
goto v___jp_423_;
}
else
{
uint8_t v___x_431_; 
v___x_431_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(v_fixed_407_, v_f_422_);
v___y_424_ = v___x_431_;
goto v___jp_423_;
}
v___jp_423_:
{
if (v___y_424_ == 0)
{
lean_dec(v_f_422_);
lean_dec(v_dual_411_);
lean_dec(v_target_410_);
lean_dec_ref(v_x_408_);
return v___y_424_;
}
else
{
lean_object* v___x_425_; lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; uint8_t v___x_429_; 
v___x_425_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v_rows_406_, v_dual_411_);
lean_inc_ref(v_x_408_);
v___x_426_ = lp_TensorEngine_TensorEngine_Solver_eval(v_f_422_, v_x_408_);
v___x_427_ = l_Rat_sub(v___x_425_, v___x_426_);
v___x_428_ = lean_apply_1(v_x_408_, v_target_410_);
v___x_429_ = l_Rat_instDecidableLe(v___x_427_, v___x_428_);
return v___x_429_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_stepOk___boxed(lean_object* v_rows_434_, lean_object* v_fixed_435_, lean_object* v_x_436_, lean_object* v_s_437_){
_start:
{
uint8_t v_res_438_; lean_object* v_r_439_; 
v_res_438_ = lp_TensorEngine_TensorEngine_Solver_stepOk(v_rows_434_, v_fixed_435_, v_x_436_, v_s_437_);
lean_dec(v_fixed_435_);
lean_dec(v_rows_434_);
v_r_439_ = lean_box(v_res_438_);
return v_r_439_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_stepsOk(lean_object* v_rows_440_, lean_object* v_x_441_, lean_object* v_x_442_, lean_object* v_x_443_){
_start:
{
if (lean_obj_tag(v_x_443_) == 0)
{
uint8_t v___x_444_; 
lean_dec(v_x_442_);
lean_dec_ref(v_x_441_);
v___x_444_ = 1;
return v___x_444_;
}
else
{
lean_object* v_head_445_; lean_object* v_tail_446_; lean_object* v___x_448_; uint8_t v_isShared_449_; uint8_t v_isSharedCheck_458_; 
v_head_445_ = lean_ctor_get(v_x_443_, 0);
v_tail_446_ = lean_ctor_get(v_x_443_, 1);
v_isSharedCheck_458_ = !lean_is_exclusive(v_x_443_);
if (v_isSharedCheck_458_ == 0)
{
v___x_448_ = v_x_443_;
v_isShared_449_ = v_isSharedCheck_458_;
goto v_resetjp_447_;
}
else
{
lean_inc(v_tail_446_);
lean_inc(v_head_445_);
lean_dec(v_x_443_);
v___x_448_ = lean_box(0);
v_isShared_449_ = v_isSharedCheck_458_;
goto v_resetjp_447_;
}
v_resetjp_447_:
{
uint8_t v___x_450_; 
lean_inc(v_head_445_);
lean_inc_ref(v_x_441_);
v___x_450_ = lp_TensorEngine_TensorEngine_Solver_stepOk(v_rows_440_, v_x_442_, v_x_441_, v_head_445_);
if (v___x_450_ == 0)
{
lean_del_object(v___x_448_);
lean_dec(v_tail_446_);
lean_dec(v_head_445_);
lean_dec(v_x_442_);
lean_dec_ref(v_x_441_);
return v___x_450_;
}
else
{
lean_object* v_target_451_; lean_object* v___x_452_; lean_object* v___x_454_; 
v_target_451_ = lean_ctor_get(v_head_445_, 0);
lean_inc(v_target_451_);
lean_dec(v_head_445_);
v___x_452_ = lean_box(0);
if (v_isShared_449_ == 0)
{
lean_ctor_set(v___x_448_, 1, v___x_452_);
lean_ctor_set(v___x_448_, 0, v_target_451_);
v___x_454_ = v___x_448_;
goto v_reusejp_453_;
}
else
{
lean_object* v_reuseFailAlloc_457_; 
v_reuseFailAlloc_457_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_457_, 0, v_target_451_);
lean_ctor_set(v_reuseFailAlloc_457_, 1, v___x_452_);
v___x_454_ = v_reuseFailAlloc_457_;
goto v_reusejp_453_;
}
v_reusejp_453_:
{
lean_object* v___x_455_; 
v___x_455_ = l_List_appendTR___redArg(v_x_442_, v___x_454_);
v_x_442_ = v___x_455_;
v_x_443_ = v_tail_446_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_stepsOk___boxed(lean_object* v_rows_459_, lean_object* v_x_460_, lean_object* v_x_461_, lean_object* v_x_462_){
_start:
{
uint8_t v_res_463_; lean_object* v_r_464_; 
v_res_463_ = lp_TensorEngine_TensorEngine_Solver_stepsOk(v_rows_459_, v_x_460_, v_x_461_, v_x_462_);
lean_dec(v_rows_459_);
v_r_464_ = lean_box(v_res_463_);
return v_r_464_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0(lean_object* v_c_465_, lean_object* v_x_466_){
_start:
{
if (lean_obj_tag(v_x_466_) == 0)
{
uint8_t v___x_467_; 
lean_dec_ref(v_c_465_);
v___x_467_ = 1;
return v___x_467_;
}
else
{
lean_object* v_head_468_; lean_object* v_tail_469_; lean_object* v_form_470_; lean_object* v_bound_471_; lean_object* v___x_472_; lean_object* v___x_473_; uint8_t v___x_474_; 
v_head_468_ = lean_ctor_get(v_x_466_, 0);
lean_inc(v_head_468_);
v_tail_469_ = lean_ctor_get(v_x_466_, 1);
lean_inc(v_tail_469_);
lean_dec_ref_known(v_x_466_, 2);
v_form_470_ = lean_ctor_get(v_head_468_, 0);
lean_inc(v_form_470_);
v_bound_471_ = lean_ctor_get(v_head_468_, 1);
lean_inc_ref(v_bound_471_);
lean_dec(v_head_468_);
lean_inc_ref(v_c_465_);
v___x_472_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_472_, 0, v_c_465_);
v___x_473_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_470_, v___x_472_);
v___x_474_ = l_Rat_instDecidableLe(v___x_473_, v_bound_471_);
if (v___x_474_ == 0)
{
lean_dec(v_tail_469_);
lean_dec_ref(v_c_465_);
return v___x_474_;
}
else
{
v_x_466_ = v_tail_469_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0___boxed(lean_object* v_c_476_, lean_object* v_x_477_){
_start:
{
uint8_t v_res_478_; lean_object* v_r_479_; 
v_res_478_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0(v_c_476_, v_x_477_);
v_r_479_ = lean_box(v_res_478_);
return v_r_479_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_check(lean_object* v_c_480_){
_start:
{
lean_object* v_rows_481_; lean_object* v_baseRowCount_482_; lean_object* v_pins_483_; lean_object* v_steps_484_; lean_object* v_infeasible_485_; uint8_t v___y_487_; lean_object* v___x_491_; uint8_t v___x_492_; 
v_rows_481_ = lean_ctor_get(v_c_480_, 1);
lean_inc(v_rows_481_);
v_baseRowCount_482_ = lean_ctor_get(v_c_480_, 2);
v_pins_483_ = lean_ctor_get(v_c_480_, 3);
lean_inc(v_pins_483_);
v_steps_484_ = lean_ctor_get(v_c_480_, 5);
lean_inc(v_steps_484_);
v_infeasible_485_ = lean_ctor_get(v_c_480_, 8);
v___x_491_ = l_List_lengthTR___redArg(v_rows_481_);
v___x_492_ = lean_nat_dec_le(v_baseRowCount_482_, v___x_491_);
lean_dec(v___x_491_);
if (v___x_492_ == 0)
{
v___y_487_ = v___x_492_;
goto v___jp_486_;
}
else
{
uint8_t v___x_493_; 
v___x_493_ = l_List_isEmpty___redArg(v_infeasible_485_);
v___y_487_ = v___x_493_;
goto v___jp_486_;
}
v___jp_486_:
{
if (v___y_487_ == 0)
{
lean_dec(v_steps_484_);
lean_dec(v_pins_483_);
lean_dec(v_rows_481_);
lean_dec_ref(v_c_480_);
return v___y_487_;
}
else
{
uint8_t v___x_488_; 
lean_inc(v_rows_481_);
lean_inc_ref(v_c_480_);
v___x_488_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_check_spec__0(v_c_480_, v_rows_481_);
if (v___x_488_ == 0)
{
lean_dec(v_steps_484_);
lean_dec(v_pins_483_);
lean_dec(v_rows_481_);
lean_dec_ref(v_c_480_);
return v___x_488_;
}
else
{
lean_object* v___x_489_; uint8_t v___x_490_; 
v___x_489_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_489_, 0, v_c_480_);
v___x_490_ = lp_TensorEngine_TensorEngine_Solver_stepsOk(v_rows_481_, v___x_489_, v_pins_483_, v_steps_484_);
lean_dec(v_rows_481_);
return v___x_490_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_check___boxed(lean_object* v_c_494_){
_start:
{
uint8_t v_res_495_; lean_object* v_r_496_; 
v_res_495_ = lp_TensorEngine_TensorEngine_Solver_check(v_c_494_);
v_r_496_ = lean_box(v_res_495_);
return v_r_496_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorIdx(lean_object* v_x_497_){
_start:
{
switch(lean_obj_tag(v_x_497_))
{
case 0:
{
lean_object* v___x_498_; 
v___x_498_ = lean_unsigned_to_nat(0u);
return v___x_498_;
}
case 1:
{
lean_object* v___x_499_; 
v___x_499_ = lean_unsigned_to_nat(1u);
return v___x_499_;
}
case 2:
{
lean_object* v___x_500_; 
v___x_500_ = lean_unsigned_to_nat(2u);
return v___x_500_;
}
default: 
{
lean_object* v___x_501_; 
v___x_501_ = lean_unsigned_to_nat(3u);
return v___x_501_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorIdx___boxed(lean_object* v_x_502_){
_start:
{
lean_object* v_res_503_; 
v_res_503_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorIdx(v_x_502_);
lean_dec_ref(v_x_502_);
return v_res_503_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(lean_object* v_t_504_, lean_object* v_k_505_){
_start:
{
switch(lean_obj_tag(v_t_504_))
{
case 1:
{
lean_object* v_position_506_; lean_object* v_source_507_; lean_object* v_target_508_; lean_object* v_dual_509_; lean_object* v___x_510_; 
v_position_506_ = lean_ctor_get(v_t_504_, 0);
lean_inc(v_position_506_);
v_source_507_ = lean_ctor_get(v_t_504_, 1);
lean_inc(v_source_507_);
v_target_508_ = lean_ctor_get(v_t_504_, 2);
lean_inc(v_target_508_);
v_dual_509_ = lean_ctor_get(v_t_504_, 3);
lean_inc(v_dual_509_);
lean_dec_ref_known(v_t_504_, 4);
v___x_510_ = lean_apply_4(v_k_505_, v_position_506_, v_source_507_, v_target_508_, v_dual_509_);
return v___x_510_;
}
case 3:
{
lean_object* v_position_511_; lean_object* v_source_512_; lean_object* v_targets_513_; lean_object* v_duals_514_; lean_object* v___x_515_; 
v_position_511_ = lean_ctor_get(v_t_504_, 0);
lean_inc(v_position_511_);
v_source_512_ = lean_ctor_get(v_t_504_, 1);
lean_inc(v_source_512_);
v_targets_513_ = lean_ctor_get(v_t_504_, 2);
lean_inc(v_targets_513_);
v_duals_514_ = lean_ctor_get(v_t_504_, 3);
lean_inc(v_duals_514_);
lean_dec_ref_known(v_t_504_, 4);
v___x_515_ = lean_apply_4(v_k_505_, v_position_511_, v_source_512_, v_targets_513_, v_duals_514_);
return v___x_515_;
}
default: 
{
lean_object* v_position_516_; lean_object* v_remove_517_; lean_object* v_keep_518_; lean_object* v___x_519_; 
v_position_516_ = lean_ctor_get(v_t_504_, 0);
lean_inc(v_position_516_);
v_remove_517_ = lean_ctor_get(v_t_504_, 1);
lean_inc(v_remove_517_);
v_keep_518_ = lean_ctor_get(v_t_504_, 2);
lean_inc(v_keep_518_);
lean_dec_ref(v_t_504_);
v___x_519_ = lean_apply_3(v_k_505_, v_position_516_, v_remove_517_, v_keep_518_);
return v___x_519_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim(lean_object* v_motive_520_, lean_object* v_ctorIdx_521_, lean_object* v_t_522_, lean_object* v_h_523_, lean_object* v_k_524_){
_start:
{
lean_object* v___x_525_; 
v___x_525_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_522_, v_k_524_);
return v___x_525_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___boxed(lean_object* v_motive_526_, lean_object* v_ctorIdx_527_, lean_object* v_t_528_, lean_object* v_h_529_, lean_object* v_k_530_){
_start:
{
lean_object* v_res_531_; 
v_res_531_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim(v_motive_526_, v_ctorIdx_527_, v_t_528_, v_h_529_, v_k_530_);
lean_dec(v_ctorIdx_527_);
return v_res_531_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_duplicate_elim___redArg(lean_object* v_t_532_, lean_object* v_duplicate_533_){
_start:
{
lean_object* v___x_534_; 
v___x_534_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_532_, v_duplicate_533_);
return v___x_534_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_duplicate_elim(lean_object* v_motive_535_, lean_object* v_t_536_, lean_object* v_h_537_, lean_object* v_duplicate_538_){
_start:
{
lean_object* v___x_539_; 
v___x_539_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_536_, v_duplicate_538_);
return v___x_539_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_alternative_elim___redArg(lean_object* v_t_540_, lean_object* v_alternative_541_){
_start:
{
lean_object* v___x_542_; 
v___x_542_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_540_, v_alternative_541_);
return v___x_542_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_alternative_elim(lean_object* v_motive_543_, lean_object* v_t_544_, lean_object* v_h_545_, lean_object* v_alternative_546_){
_start:
{
lean_object* v___x_547_; 
v___x_547_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_544_, v_alternative_546_);
return v___x_547_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_always_elim___redArg(lean_object* v_t_548_, lean_object* v_always_549_){
_start:
{
lean_object* v___x_550_; 
v___x_550_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_548_, v_always_549_);
return v___x_550_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_always_elim(lean_object* v_motive_551_, lean_object* v_t_552_, lean_object* v_h_553_, lean_object* v_always_554_){
_start:
{
lean_object* v___x_555_; 
v___x_555_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_552_, v_always_554_);
return v___x_555_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_desideratum_elim___redArg(lean_object* v_t_556_, lean_object* v_desideratum_557_){
_start:
{
lean_object* v___x_558_; 
v___x_558_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_556_, v_desideratum_557_);
return v___x_558_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_PruningStep_desideratum_elim(lean_object* v_motive_559_, lean_object* v_t_560_, lean_object* v_h_561_, lean_object* v_desideratum_562_){
_start:
{
lean_object* v___x_563_; 
v___x_563_ = lp_TensorEngine_TensorEngine_Solver_PruningStep_ctorElim___redArg(v_t_560_, v_desideratum_562_);
return v___x_563_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_implicationOk(lean_object* v_rows_564_, lean_object* v_source_565_, lean_object* v_target_566_, lean_object* v_dual_567_){
_start:
{
lean_object* v___y_569_; uint8_t v___y_570_; lean_object* v___y_575_; 
if (lean_obj_tag(v_source_565_) == 0)
{
lean_object* v___x_583_; 
v___x_583_ = lean_box(0);
v___y_575_ = v___x_583_;
goto v___jp_574_;
}
else
{
lean_object* v_val_584_; lean_object* v___x_585_; lean_object* v___x_586_; 
v_val_584_ = lean_ctor_get(v_source_565_, 0);
v___x_585_ = lean_box(0);
lean_inc(v_val_584_);
v___x_586_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_586_, 0, v_val_584_);
lean_ctor_set(v___x_586_, 1, v___x_585_);
v___y_575_ = v___x_586_;
goto v___jp_574_;
}
v___jp_568_:
{
if (v___y_570_ == 0)
{
lean_dec(v___y_569_);
lean_dec(v_dual_567_);
lean_dec_ref(v_target_566_);
return v___y_570_;
}
else
{
lean_object* v_bound_571_; lean_object* v___x_572_; uint8_t v___x_573_; 
v_bound_571_ = lean_ctor_get(v_target_566_, 1);
lean_inc_ref(v_bound_571_);
lean_dec_ref(v_target_566_);
v___x_572_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v___y_569_, v_dual_567_);
lean_dec(v___y_569_);
v___x_573_ = l_Rat_instDecidableLe(v___x_572_, v_bound_571_);
return v___x_573_;
}
}
v___jp_574_:
{
lean_object* v_assumptions_576_; uint8_t v___x_577_; 
v_assumptions_576_ = l_List_appendTR___redArg(v_rows_564_, v___y_575_);
lean_inc(v_dual_567_);
v___x_577_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_dual_567_);
if (v___x_577_ == 0)
{
v___y_569_ = v_assumptions_576_;
v___y_570_ = v___x_577_;
goto v___jp_568_;
}
else
{
lean_object* v_form_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; uint8_t v___x_582_; 
v_form_578_ = lean_ctor_get(v_target_566_, 0);
lean_inc(v_dual_567_);
v___x_579_ = lp_TensorEngine_TensorEngine_Solver_combine(v_assumptions_576_, v_dual_567_);
v___x_580_ = lp_TensorEngine_TensorEngine_Solver_clean(v___x_579_);
lean_inc(v_form_578_);
v___x_581_ = lp_TensorEngine_TensorEngine_Solver_clean(v_form_578_);
v___x_582_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v___x_580_, v___x_581_);
lean_dec(v___x_581_);
lean_dec(v___x_580_);
v___y_569_ = v_assumptions_576_;
v___y_570_ = v___x_582_;
goto v___jp_568_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_implicationOk___boxed(lean_object* v_rows_587_, lean_object* v_source_588_, lean_object* v_target_589_, lean_object* v_dual_590_){
_start:
{
uint8_t v_res_591_; lean_object* v_r_592_; 
v_res_591_ = lp_TensorEngine_TensorEngine_Solver_implicationOk(v_rows_587_, v_source_588_, v_target_589_, v_dual_590_);
lean_dec(v_source_588_);
v_r_592_ = lean_box(v_res_591_);
return v_r_592_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0(lean_object* v_val_593_, lean_object* v_targets_594_, lean_object* v_duals_595_, lean_object* v_val_596_, lean_object* v_position_597_, lean_object* v_source_598_, lean_object* v_rows_599_, lean_object* v_x_600_){
_start:
{
if (lean_obj_tag(v_x_600_) == 0)
{
uint8_t v___x_601_; 
lean_dec(v_rows_599_);
v___x_601_ = 1;
return v___x_601_;
}
else
{
lean_object* v_head_602_; lean_object* v_tail_603_; uint8_t v___y_605_; uint8_t v___x_607_; lean_object* v___x_608_; 
v_head_602_ = lean_ctor_get(v_x_600_, 0);
lean_inc_n(v_head_602_, 2);
v_tail_603_ = lean_ctor_get(v_x_600_, 1);
lean_inc(v_tail_603_);
lean_dec_ref_known(v_x_600_, 2);
v___x_607_ = lean_nat_dec_eq(v_position_597_, v_source_598_);
v___x_608_ = l_List_get_x3fInternal___redArg(v_val_593_, v_head_602_);
if (lean_obj_tag(v___x_608_) == 1)
{
lean_object* v___x_609_; 
lean_inc(v_head_602_);
v___x_609_ = l_List_get_x3fInternal___redArg(v_targets_594_, v_head_602_);
if (lean_obj_tag(v___x_609_) == 1)
{
lean_object* v_val_610_; lean_object* v___x_611_; 
v_val_610_ = lean_ctor_get(v___x_609_, 0);
lean_inc(v_val_610_);
lean_dec_ref_known(v___x_609_, 1);
v___x_611_ = l_List_get_x3fInternal___redArg(v_duals_595_, v_head_602_);
if (lean_obj_tag(v___x_611_) == 1)
{
lean_object* v_val_612_; lean_object* v___x_613_; 
v_val_612_ = lean_ctor_get(v___x_611_, 0);
lean_inc(v_val_612_);
lean_dec_ref_known(v___x_611_, 1);
v___x_613_ = l_List_get_x3fInternal___redArg(v_val_596_, v_val_610_);
if (lean_obj_tag(v___x_613_) == 0)
{
lean_dec(v_val_612_);
lean_dec_ref_known(v___x_608_, 1);
v___y_605_ = v___x_607_;
goto v___jp_604_;
}
else
{
lean_object* v_val_614_; uint8_t v___x_615_; 
v_val_614_ = lean_ctor_get(v___x_613_, 0);
lean_inc(v_val_614_);
lean_dec_ref_known(v___x_613_, 1);
lean_inc(v_rows_599_);
v___x_615_ = lp_TensorEngine_TensorEngine_Solver_implicationOk(v_rows_599_, v___x_608_, v_val_614_, v_val_612_);
lean_dec_ref_known(v___x_608_, 1);
v___y_605_ = v___x_615_;
goto v___jp_604_;
}
}
else
{
lean_dec(v___x_611_);
lean_dec(v_val_610_);
lean_dec_ref_known(v___x_608_, 1);
v___y_605_ = v___x_607_;
goto v___jp_604_;
}
}
else
{
lean_dec_ref_known(v___x_608_, 1);
lean_dec(v___x_609_);
lean_dec(v_head_602_);
v___y_605_ = v___x_607_;
goto v___jp_604_;
}
}
else
{
lean_dec(v___x_608_);
lean_dec(v_head_602_);
v___y_605_ = v___x_607_;
goto v___jp_604_;
}
v___jp_604_:
{
if (v___y_605_ == 0)
{
lean_dec(v_tail_603_);
lean_dec(v_rows_599_);
return v___y_605_;
}
else
{
v_x_600_ = v_tail_603_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0___boxed(lean_object* v_val_616_, lean_object* v_targets_617_, lean_object* v_duals_618_, lean_object* v_val_619_, lean_object* v_position_620_, lean_object* v_source_621_, lean_object* v_rows_622_, lean_object* v_x_623_){
_start:
{
uint8_t v_res_624_; lean_object* v_r_625_; 
v_res_624_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0(v_val_616_, v_targets_617_, v_duals_618_, v_val_619_, v_position_620_, v_source_621_, v_rows_622_, v_x_623_);
lean_dec(v_source_621_);
lean_dec(v_position_620_);
lean_dec(v_val_619_);
lean_dec(v_duals_618_);
lean_dec(v_targets_617_);
lean_dec(v_val_616_);
v_r_625_ = lean_box(v_res_624_);
return v_r_625_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningStep(lean_object* v_rows_630_, lean_object* v_state_631_, lean_object* v_x_632_){
_start:
{
switch(lean_obj_tag(v_x_632_))
{
case 0:
{
lean_object* v_position_633_; lean_object* v_remove_634_; lean_object* v_keep_635_; lean_object* v___x_636_; 
lean_dec(v_rows_630_);
v_position_633_ = lean_ctor_get(v_x_632_, 0);
lean_inc_n(v_position_633_, 2);
v_remove_634_ = lean_ctor_get(v_x_632_, 1);
lean_inc(v_remove_634_);
v_keep_635_ = lean_ctor_get(v_x_632_, 2);
lean_inc(v_keep_635_);
lean_dec_ref_known(v_x_632_, 3);
v___x_636_ = l_List_get_x3fInternal___redArg(v_state_631_, v_position_633_);
if (lean_obj_tag(v___x_636_) == 0)
{
lean_object* v___x_637_; 
lean_dec(v_keep_635_);
lean_dec(v_remove_634_);
lean_dec(v_position_633_);
lean_dec(v_state_631_);
v___x_637_ = lean_box(0);
return v___x_637_;
}
else
{
lean_object* v_val_638_; lean_object* v___x_639_; 
v_val_638_ = lean_ctor_get(v___x_636_, 0);
lean_inc(v_val_638_);
lean_dec_ref_known(v___x_636_, 1);
lean_inc(v_remove_634_);
v___x_639_ = l_List_get_x3fInternal___redArg(v_val_638_, v_remove_634_);
if (lean_obj_tag(v___x_639_) == 0)
{
lean_object* v___x_640_; 
lean_dec(v_val_638_);
lean_dec(v_keep_635_);
lean_dec(v_remove_634_);
lean_dec(v_position_633_);
lean_dec(v_state_631_);
v___x_640_ = lean_box(0);
return v___x_640_;
}
else
{
lean_object* v_val_641_; lean_object* v___x_642_; 
v_val_641_ = lean_ctor_get(v___x_639_, 0);
lean_inc(v_val_641_);
lean_dec_ref_known(v___x_639_, 1);
lean_inc(v_keep_635_);
v___x_642_ = l_List_get_x3fInternal___redArg(v_val_638_, v_keep_635_);
if (lean_obj_tag(v___x_642_) == 0)
{
lean_object* v___x_643_; 
lean_dec(v_val_641_);
lean_dec(v_val_638_);
lean_dec(v_keep_635_);
lean_dec(v_remove_634_);
lean_dec(v_position_633_);
lean_dec(v_state_631_);
v___x_643_ = lean_box(0);
return v___x_643_;
}
else
{
lean_object* v_val_644_; lean_object* v___x_646_; uint8_t v_isShared_647_; uint8_t v_isSharedCheck_658_; 
v_val_644_ = lean_ctor_get(v___x_642_, 0);
v_isSharedCheck_658_ = !lean_is_exclusive(v___x_642_);
if (v_isSharedCheck_658_ == 0)
{
v___x_646_ = v___x_642_;
v_isShared_647_ = v_isSharedCheck_658_;
goto v_resetjp_645_;
}
else
{
lean_inc(v_val_644_);
lean_dec(v___x_642_);
v___x_646_ = lean_box(0);
v_isShared_647_ = v_isSharedCheck_658_;
goto v_resetjp_645_;
}
v_resetjp_645_:
{
uint8_t v___x_648_; 
v___x_648_ = lean_nat_dec_eq(v_remove_634_, v_keep_635_);
lean_dec(v_keep_635_);
if (v___x_648_ == 0)
{
uint8_t v___x_649_; 
v___x_649_ = lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow_decEq(v_val_641_, v_val_644_);
if (v___x_649_ == 0)
{
lean_object* v___x_650_; 
lean_del_object(v___x_646_);
lean_dec(v_val_638_);
lean_dec(v_remove_634_);
lean_dec(v_position_633_);
lean_dec(v_state_631_);
v___x_650_ = lean_box(0);
return v___x_650_;
}
else
{
lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_655_; 
v___x_651_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0));
lean_inc(v_val_638_);
v___x_652_ = l___private_Init_Data_List_Impl_0__List_eraseIdxTR_go___redArg(v_val_638_, v_val_638_, v_remove_634_, v___x_651_);
lean_dec(v_val_638_);
lean_inc(v_state_631_);
v___x_653_ = l___private_Init_Data_List_Impl_0__List_setTR_go___redArg(v_state_631_, v___x_652_, v_state_631_, v_position_633_, v___x_651_);
lean_dec(v_state_631_);
if (v_isShared_647_ == 0)
{
lean_ctor_set(v___x_646_, 0, v___x_653_);
v___x_655_ = v___x_646_;
goto v_reusejp_654_;
}
else
{
lean_object* v_reuseFailAlloc_656_; 
v_reuseFailAlloc_656_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_656_, 0, v___x_653_);
v___x_655_ = v_reuseFailAlloc_656_;
goto v_reusejp_654_;
}
v_reusejp_654_:
{
return v___x_655_;
}
}
}
else
{
lean_object* v___x_657_; 
lean_del_object(v___x_646_);
lean_dec(v_val_644_);
lean_dec(v_val_641_);
lean_dec(v_val_638_);
lean_dec(v_remove_634_);
lean_dec(v_position_633_);
lean_dec(v_state_631_);
v___x_657_ = lean_box(0);
return v___x_657_;
}
}
}
}
}
}
case 1:
{
lean_object* v_position_659_; lean_object* v_source_660_; lean_object* v_target_661_; lean_object* v_dual_662_; lean_object* v___x_663_; 
v_position_659_ = lean_ctor_get(v_x_632_, 0);
lean_inc_n(v_position_659_, 2);
v_source_660_ = lean_ctor_get(v_x_632_, 1);
lean_inc(v_source_660_);
v_target_661_ = lean_ctor_get(v_x_632_, 2);
lean_inc(v_target_661_);
v_dual_662_ = lean_ctor_get(v_x_632_, 3);
lean_inc(v_dual_662_);
lean_dec_ref_known(v_x_632_, 4);
v___x_663_ = l_List_get_x3fInternal___redArg(v_state_631_, v_position_659_);
if (lean_obj_tag(v___x_663_) == 0)
{
lean_object* v___x_664_; 
lean_dec(v_dual_662_);
lean_dec(v_target_661_);
lean_dec(v_source_660_);
lean_dec(v_position_659_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_664_ = lean_box(0);
return v___x_664_;
}
else
{
lean_object* v_val_665_; lean_object* v___x_666_; 
v_val_665_ = lean_ctor_get(v___x_663_, 0);
lean_inc(v_val_665_);
lean_dec_ref_known(v___x_663_, 1);
lean_inc(v_source_660_);
v___x_666_ = l_List_get_x3fInternal___redArg(v_val_665_, v_source_660_);
if (lean_obj_tag(v___x_666_) == 0)
{
lean_object* v___x_667_; 
lean_dec(v_val_665_);
lean_dec(v_dual_662_);
lean_dec(v_target_661_);
lean_dec(v_source_660_);
lean_dec(v_position_659_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_667_ = lean_box(0);
return v___x_667_;
}
else
{
lean_object* v___x_668_; 
lean_inc(v_target_661_);
v___x_668_ = l_List_get_x3fInternal___redArg(v_val_665_, v_target_661_);
if (lean_obj_tag(v___x_668_) == 0)
{
lean_object* v___x_669_; 
lean_dec_ref_known(v___x_666_, 1);
lean_dec(v_val_665_);
lean_dec(v_dual_662_);
lean_dec(v_target_661_);
lean_dec(v_source_660_);
lean_dec(v_position_659_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_669_ = lean_box(0);
return v___x_669_;
}
else
{
lean_object* v_val_670_; lean_object* v___x_672_; uint8_t v_isShared_673_; uint8_t v_isSharedCheck_684_; 
v_val_670_ = lean_ctor_get(v___x_668_, 0);
v_isSharedCheck_684_ = !lean_is_exclusive(v___x_668_);
if (v_isSharedCheck_684_ == 0)
{
v___x_672_ = v___x_668_;
v_isShared_673_ = v_isSharedCheck_684_;
goto v_resetjp_671_;
}
else
{
lean_inc(v_val_670_);
lean_dec(v___x_668_);
v___x_672_ = lean_box(0);
v_isShared_673_ = v_isSharedCheck_684_;
goto v_resetjp_671_;
}
v_resetjp_671_:
{
uint8_t v___x_674_; 
v___x_674_ = lean_nat_dec_eq(v_source_660_, v_target_661_);
lean_dec(v_target_661_);
if (v___x_674_ == 0)
{
uint8_t v___x_675_; 
v___x_675_ = lp_TensorEngine_TensorEngine_Solver_implicationOk(v_rows_630_, v___x_666_, v_val_670_, v_dual_662_);
lean_dec_ref_known(v___x_666_, 1);
if (v___x_675_ == 0)
{
lean_object* v___x_676_; 
lean_del_object(v___x_672_);
lean_dec(v_val_665_);
lean_dec(v_source_660_);
lean_dec(v_position_659_);
lean_dec(v_state_631_);
v___x_676_ = lean_box(0);
return v___x_676_;
}
else
{
lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_681_; 
v___x_677_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0));
lean_inc(v_val_665_);
v___x_678_ = l___private_Init_Data_List_Impl_0__List_eraseIdxTR_go___redArg(v_val_665_, v_val_665_, v_source_660_, v___x_677_);
lean_dec(v_val_665_);
lean_inc(v_state_631_);
v___x_679_ = l___private_Init_Data_List_Impl_0__List_setTR_go___redArg(v_state_631_, v___x_678_, v_state_631_, v_position_659_, v___x_677_);
lean_dec(v_state_631_);
if (v_isShared_673_ == 0)
{
lean_ctor_set(v___x_672_, 0, v___x_679_);
v___x_681_ = v___x_672_;
goto v_reusejp_680_;
}
else
{
lean_object* v_reuseFailAlloc_682_; 
v_reuseFailAlloc_682_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_682_, 0, v___x_679_);
v___x_681_ = v_reuseFailAlloc_682_;
goto v_reusejp_680_;
}
v_reusejp_680_:
{
return v___x_681_;
}
}
}
else
{
lean_object* v___x_683_; 
lean_del_object(v___x_672_);
lean_dec(v_val_670_);
lean_dec_ref_known(v___x_666_, 1);
lean_dec(v_val_665_);
lean_dec(v_dual_662_);
lean_dec(v_source_660_);
lean_dec(v_position_659_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_683_ = lean_box(0);
return v___x_683_;
}
}
}
}
}
}
case 2:
{
lean_object* v_position_685_; lean_object* v_target_686_; lean_object* v_dual_687_; lean_object* v___x_688_; 
v_position_685_ = lean_ctor_get(v_x_632_, 0);
lean_inc_n(v_position_685_, 2);
v_target_686_ = lean_ctor_get(v_x_632_, 1);
lean_inc(v_target_686_);
v_dual_687_ = lean_ctor_get(v_x_632_, 2);
lean_inc(v_dual_687_);
lean_dec_ref_known(v_x_632_, 3);
v___x_688_ = l_List_get_x3fInternal___redArg(v_state_631_, v_position_685_);
if (lean_obj_tag(v___x_688_) == 0)
{
lean_object* v___x_689_; 
lean_dec(v_dual_687_);
lean_dec(v_target_686_);
lean_dec(v_position_685_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_689_ = lean_box(0);
return v___x_689_;
}
else
{
lean_object* v_val_690_; lean_object* v___x_691_; 
v_val_690_ = lean_ctor_get(v___x_688_, 0);
lean_inc(v_val_690_);
lean_dec_ref_known(v___x_688_, 1);
v___x_691_ = l_List_get_x3fInternal___redArg(v_val_690_, v_target_686_);
lean_dec(v_val_690_);
if (lean_obj_tag(v___x_691_) == 0)
{
lean_object* v___x_692_; 
lean_dec(v_dual_687_);
lean_dec(v_position_685_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_692_ = lean_box(0);
return v___x_692_;
}
else
{
lean_object* v_val_693_; lean_object* v___x_695_; uint8_t v_isShared_696_; uint8_t v_isSharedCheck_704_; 
v_val_693_ = lean_ctor_get(v___x_691_, 0);
v_isSharedCheck_704_ = !lean_is_exclusive(v___x_691_);
if (v_isSharedCheck_704_ == 0)
{
v___x_695_ = v___x_691_;
v_isShared_696_ = v_isSharedCheck_704_;
goto v_resetjp_694_;
}
else
{
lean_inc(v_val_693_);
lean_dec(v___x_691_);
v___x_695_ = lean_box(0);
v_isShared_696_ = v_isSharedCheck_704_;
goto v_resetjp_694_;
}
v_resetjp_694_:
{
lean_object* v___x_697_; uint8_t v___x_698_; 
v___x_697_ = lean_box(0);
v___x_698_ = lp_TensorEngine_TensorEngine_Solver_implicationOk(v_rows_630_, v___x_697_, v_val_693_, v_dual_687_);
if (v___x_698_ == 0)
{
lean_del_object(v___x_695_);
lean_dec(v_position_685_);
lean_dec(v_state_631_);
return v___x_697_;
}
else
{
lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_702_; 
v___x_699_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__1));
lean_inc(v_state_631_);
v___x_700_ = l___private_Init_Data_List_Impl_0__List_eraseIdxTR_go___redArg(v_state_631_, v_state_631_, v_position_685_, v___x_699_);
lean_dec(v_state_631_);
if (v_isShared_696_ == 0)
{
lean_ctor_set(v___x_695_, 0, v___x_700_);
v___x_702_ = v___x_695_;
goto v_reusejp_701_;
}
else
{
lean_object* v_reuseFailAlloc_703_; 
v_reuseFailAlloc_703_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_703_, 0, v___x_700_);
v___x_702_ = v_reuseFailAlloc_703_;
goto v_reusejp_701_;
}
v_reusejp_701_:
{
return v___x_702_;
}
}
}
}
}
}
default: 
{
lean_object* v_position_705_; lean_object* v_source_706_; lean_object* v_targets_707_; lean_object* v_duals_708_; lean_object* v___x_709_; 
v_position_705_ = lean_ctor_get(v_x_632_, 0);
lean_inc_n(v_position_705_, 2);
v_source_706_ = lean_ctor_get(v_x_632_, 1);
lean_inc(v_source_706_);
v_targets_707_ = lean_ctor_get(v_x_632_, 2);
lean_inc(v_targets_707_);
v_duals_708_ = lean_ctor_get(v_x_632_, 3);
lean_inc(v_duals_708_);
lean_dec_ref_known(v_x_632_, 4);
v___x_709_ = l_List_get_x3fInternal___redArg(v_state_631_, v_position_705_);
if (lean_obj_tag(v___x_709_) == 0)
{
lean_object* v___x_710_; 
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_source_706_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_710_ = lean_box(0);
return v___x_710_;
}
else
{
lean_object* v_val_711_; lean_object* v___x_712_; 
v_val_711_ = lean_ctor_get(v___x_709_, 0);
lean_inc(v_val_711_);
lean_dec_ref_known(v___x_709_, 1);
lean_inc(v_source_706_);
v___x_712_ = l_List_get_x3fInternal___redArg(v_state_631_, v_source_706_);
if (lean_obj_tag(v___x_712_) == 0)
{
lean_object* v___x_713_; 
lean_dec(v_val_711_);
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_source_706_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_713_ = lean_box(0);
return v___x_713_;
}
else
{
lean_object* v_val_714_; lean_object* v___x_716_; uint8_t v_isShared_717_; uint8_t v_isSharedCheck_735_; 
v_val_714_ = lean_ctor_get(v___x_712_, 0);
v_isSharedCheck_735_ = !lean_is_exclusive(v___x_712_);
if (v_isSharedCheck_735_ == 0)
{
v___x_716_ = v___x_712_;
v_isShared_717_ = v_isSharedCheck_735_;
goto v_resetjp_715_;
}
else
{
lean_inc(v_val_714_);
lean_dec(v___x_712_);
v___x_716_ = lean_box(0);
v_isShared_717_ = v_isSharedCheck_735_;
goto v_resetjp_715_;
}
v_resetjp_715_:
{
uint8_t v___x_718_; 
v___x_718_ = lean_nat_dec_eq(v_position_705_, v_source_706_);
if (v___x_718_ == 0)
{
lean_object* v___x_719_; lean_object* v___x_720_; uint8_t v___x_721_; 
v___x_719_ = l_List_lengthTR___redArg(v_targets_707_);
v___x_720_ = l_List_lengthTR___redArg(v_val_714_);
v___x_721_ = lean_nat_dec_eq(v___x_719_, v___x_720_);
lean_dec(v___x_719_);
if (v___x_721_ == 0)
{
lean_object* v___x_722_; 
lean_dec(v___x_720_);
lean_del_object(v___x_716_);
lean_dec(v_val_714_);
lean_dec(v_val_711_);
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_source_706_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_722_ = lean_box(0);
return v___x_722_;
}
else
{
lean_object* v___x_723_; uint8_t v___x_724_; 
v___x_723_ = l_List_lengthTR___redArg(v_duals_708_);
v___x_724_ = lean_nat_dec_eq(v___x_723_, v___x_720_);
lean_dec(v___x_723_);
if (v___x_724_ == 0)
{
lean_object* v___x_725_; 
lean_dec(v___x_720_);
lean_del_object(v___x_716_);
lean_dec(v_val_714_);
lean_dec(v_val_711_);
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_source_706_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_725_ = lean_box(0);
return v___x_725_;
}
else
{
lean_object* v___x_726_; uint8_t v___x_727_; 
v___x_726_ = l_List_range(v___x_720_);
v___x_727_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_pruningStep_spec__0(v_val_714_, v_targets_707_, v_duals_708_, v_val_711_, v_position_705_, v_source_706_, v_rows_630_, v___x_726_);
lean_dec(v_source_706_);
lean_dec(v_val_711_);
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_val_714_);
if (v___x_727_ == 0)
{
lean_object* v___x_728_; 
lean_del_object(v___x_716_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
v___x_728_ = lean_box(0);
return v___x_728_;
}
else
{
lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_732_; 
v___x_729_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__1));
lean_inc(v_state_631_);
v___x_730_ = l___private_Init_Data_List_Impl_0__List_eraseIdxTR_go___redArg(v_state_631_, v_state_631_, v_position_705_, v___x_729_);
lean_dec(v_state_631_);
if (v_isShared_717_ == 0)
{
lean_ctor_set(v___x_716_, 0, v___x_730_);
v___x_732_ = v___x_716_;
goto v_reusejp_731_;
}
else
{
lean_object* v_reuseFailAlloc_733_; 
v_reuseFailAlloc_733_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_733_, 0, v___x_730_);
v___x_732_ = v_reuseFailAlloc_733_;
goto v_reusejp_731_;
}
v_reusejp_731_:
{
return v___x_732_;
}
}
}
}
}
else
{
lean_object* v___x_734_; 
lean_del_object(v___x_716_);
lean_dec(v_val_714_);
lean_dec(v_val_711_);
lean_dec(v_duals_708_);
lean_dec(v_targets_707_);
lean_dec(v_source_706_);
lean_dec(v_position_705_);
lean_dec(v_state_631_);
lean_dec(v_rows_630_);
v___x_734_ = lean_box(0);
return v___x_734_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningReplay(lean_object* v_rows_736_, lean_object* v_x_737_, lean_object* v_x_738_){
_start:
{
if (lean_obj_tag(v_x_738_) == 0)
{
lean_object* v___x_739_; 
lean_dec(v_rows_736_);
v___x_739_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_739_, 0, v_x_737_);
return v___x_739_;
}
else
{
lean_object* v_head_740_; lean_object* v_tail_741_; lean_object* v___x_742_; 
v_head_740_ = lean_ctor_get(v_x_738_, 0);
lean_inc(v_head_740_);
v_tail_741_ = lean_ctor_get(v_x_738_, 1);
lean_inc(v_tail_741_);
lean_dec_ref_known(v_x_738_, 2);
lean_inc(v_rows_736_);
v___x_742_ = lp_TensorEngine_TensorEngine_Solver_pruningStep(v_rows_736_, v_x_737_, v_head_740_);
if (lean_obj_tag(v___x_742_) == 0)
{
lean_dec(v_tail_741_);
lean_dec(v_rows_736_);
return v___x_742_;
}
else
{
lean_object* v_val_743_; 
v_val_743_ = lean_ctor_get(v___x_742_, 0);
lean_inc(v_val_743_);
lean_dec_ref_known(v___x_742_, 1);
v_x_737_ = v_val_743_;
v_x_738_ = v_tail_741_;
goto _start;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0(lean_object* v_a_745_, lean_object* v_b_746_){
_start:
{
lean_object* v___x_747_; uint8_t v___x_748_; 
v___x_747_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_instDecidableEqRow___boxed), 2, 0);
v___x_748_ = l_instDecidableEqList___redArg(v___x_747_, v_a_745_, v_b_746_);
return v___x_748_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0___boxed(lean_object* v_a_749_, lean_object* v_b_750_){
_start:
{
uint8_t v_res_751_; lean_object* v_r_752_; 
v_res_751_ = lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__0(v_a_749_, v_b_750_);
v_r_752_ = lean_box(v_res_751_);
return v_r_752_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1(lean_object* v___f_753_, lean_object* v_a_754_, lean_object* v_b_755_){
_start:
{
uint8_t v___x_756_; 
v___x_756_ = l_instDecidableEqList___redArg(v___f_753_, v_a_754_, v_b_755_);
return v___x_756_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1___boxed(lean_object* v___f_757_, lean_object* v_a_758_, lean_object* v_b_759_){
_start:
{
uint8_t v_res_760_; lean_object* v_r_761_; 
v_res_760_ = lp_TensorEngine_TensorEngine_Solver_pruningCheck___lam__1(v___f_757_, v_a_758_, v_b_759_);
v_r_761_ = lean_box(v_res_760_);
return v_r_761_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0(lean_object* v_x_762_, lean_object* v_x_763_){
_start:
{
if (lean_obj_tag(v_x_762_) == 0)
{
if (lean_obj_tag(v_x_763_) == 0)
{
uint8_t v___x_764_; 
v___x_764_ = 1;
return v___x_764_;
}
else
{
uint8_t v___x_765_; 
v___x_765_ = 0;
return v___x_765_;
}
}
else
{
if (lean_obj_tag(v_x_763_) == 0)
{
uint8_t v___x_766_; 
v___x_766_ = 0;
return v___x_766_;
}
else
{
lean_object* v_head_767_; lean_object* v_tail_768_; lean_object* v_head_769_; lean_object* v_tail_770_; uint8_t v___x_771_; 
v_head_767_ = lean_ctor_get(v_x_762_, 0);
v_tail_768_ = lean_ctor_get(v_x_762_, 1);
v_head_769_ = lean_ctor_get(v_x_763_, 0);
v_tail_770_ = lean_ctor_get(v_x_763_, 1);
v___x_771_ = lp_TensorEngine_TensorEngine_Solver_instBEqRow_beq(v_head_767_, v_head_769_);
if (v___x_771_ == 0)
{
return v___x_771_;
}
else
{
v_x_762_ = v_tail_768_;
v_x_763_ = v_tail_770_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0___boxed(lean_object* v_x_773_, lean_object* v_x_774_){
_start:
{
uint8_t v_res_775_; lean_object* v_r_776_; 
v_res_775_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0(v_x_773_, v_x_774_);
lean_dec(v_x_774_);
lean_dec(v_x_773_);
v_r_776_ = lean_box(v_res_775_);
return v_r_776_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pruningCheck(lean_object* v_baseRows_780_, lean_object* v_lp_781_, lean_object* v_trace_782_){
_start:
{
lean_object* v_rows_783_; lean_object* v_baseRowCount_784_; lean_object* v___f_785_; uint8_t v___y_787_; lean_object* v___x_794_; uint8_t v___x_795_; 
v_rows_783_ = lean_ctor_get(v_lp_781_, 1);
lean_inc(v_rows_783_);
v_baseRowCount_784_ = lean_ctor_get(v_lp_781_, 2);
lean_inc(v_baseRowCount_784_);
lean_dec_ref(v_lp_781_);
v___f_785_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningCheck___closed__1));
v___x_794_ = l_List_lengthTR___redArg(v_baseRows_780_);
v___x_795_ = lean_nat_dec_eq(v_baseRowCount_784_, v___x_794_);
lean_dec(v___x_794_);
if (v___x_795_ == 0)
{
lean_dec(v_baseRowCount_784_);
lean_dec(v_rows_783_);
v___y_787_ = v___x_795_;
goto v___jp_786_;
}
else
{
lean_object* v___x_796_; lean_object* v___x_797_; uint8_t v___x_798_; 
v___x_796_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_pruningStep___closed__0));
lean_inc(v_rows_783_);
v___x_797_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v_rows_783_, v_rows_783_, v_baseRowCount_784_, v___x_796_);
lean_dec(v_rows_783_);
v___x_798_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0(v___x_797_, v_baseRows_780_);
lean_dec(v___x_797_);
v___y_787_ = v___x_798_;
goto v___jp_786_;
}
v___jp_786_:
{
if (v___y_787_ == 0)
{
lean_dec_ref(v_trace_782_);
lean_dec(v_baseRows_780_);
return v___y_787_;
}
else
{
lean_object* v_before_788_; lean_object* v_after_789_; lean_object* v_steps_790_; lean_object* v___x_791_; lean_object* v___x_792_; uint8_t v___x_793_; 
v_before_788_ = lean_ctor_get(v_trace_782_, 0);
lean_inc(v_before_788_);
v_after_789_ = lean_ctor_get(v_trace_782_, 1);
lean_inc(v_after_789_);
v_steps_790_ = lean_ctor_get(v_trace_782_, 2);
lean_inc(v_steps_790_);
lean_dec_ref(v_trace_782_);
v___x_791_ = lp_TensorEngine_TensorEngine_Solver_pruningReplay(v_baseRows_780_, v_before_788_, v_steps_790_);
v___x_792_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_792_, 0, v_after_789_);
v___x_793_ = l_Option_instDecidableEq___redArg(v___f_785_, v___x_791_, v___x_792_);
return v___x_793_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pruningCheck___boxed(lean_object* v_baseRows_799_, lean_object* v_lp_800_, lean_object* v_trace_801_){
_start:
{
uint8_t v_res_802_; lean_object* v_r_803_; 
v_res_802_ = lp_TensorEngine_TensorEngine_Solver_pruningCheck(v_baseRows_799_, v_lp_800_, v_trace_801_);
v_r_803_ = lean_box(v_res_802_);
return v_r_803_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorIdx(lean_object* v_x_804_){
_start:
{
if (lean_obj_tag(v_x_804_) == 0)
{
lean_object* v___x_805_; 
v___x_805_ = lean_unsigned_to_nat(0u);
return v___x_805_;
}
else
{
lean_object* v___x_806_; 
v___x_806_ = lean_unsigned_to_nat(1u);
return v___x_806_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorIdx___boxed(lean_object* v_x_807_){
_start:
{
lean_object* v_res_808_; 
v_res_808_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorIdx(v_x_807_);
lean_dec_ref(v_x_807_);
return v_res_808_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(lean_object* v_t_809_, lean_object* v_k_810_){
_start:
{
if (lean_obj_tag(v_t_809_) == 0)
{
lean_object* v_certificate_811_; lean_object* v___x_812_; 
v_certificate_811_ = lean_ctor_get(v_t_809_, 0);
lean_inc_ref(v_certificate_811_);
lean_dec_ref_known(v_t_809_, 1);
v___x_812_ = lean_apply_1(v_k_810_, v_certificate_811_);
return v___x_812_;
}
else
{
lean_object* v_disjunction_813_; lean_object* v_children_814_; lean_object* v___x_815_; 
v_disjunction_813_ = lean_ctor_get(v_t_809_, 0);
lean_inc(v_disjunction_813_);
v_children_814_ = lean_ctor_get(v_t_809_, 1);
lean_inc(v_children_814_);
lean_dec_ref_known(v_t_809_, 2);
v___x_815_ = lean_apply_2(v_k_810_, v_disjunction_813_, v_children_814_);
return v___x_815_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim(lean_object* v_motive__1_816_, lean_object* v_ctorIdx_817_, lean_object* v_t_818_, lean_object* v_h_819_, lean_object* v_k_820_){
_start:
{
lean_object* v___x_821_; 
v___x_821_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(v_t_818_, v_k_820_);
return v___x_821_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___boxed(lean_object* v_motive__1_822_, lean_object* v_ctorIdx_823_, lean_object* v_t_824_, lean_object* v_h_825_, lean_object* v_k_826_){
_start:
{
lean_object* v_res_827_; 
v_res_827_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim(v_motive__1_822_, v_ctorIdx_823_, v_t_824_, v_h_825_, v_k_826_);
lean_dec(v_ctorIdx_823_);
return v_res_827_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_leaf_elim___redArg(lean_object* v_t_828_, lean_object* v_leaf_829_){
_start:
{
lean_object* v___x_830_; 
v___x_830_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(v_t_828_, v_leaf_829_);
return v___x_830_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_leaf_elim(lean_object* v_motive__1_831_, lean_object* v_t_832_, lean_object* v_h_833_, lean_object* v_leaf_834_){
_start:
{
lean_object* v___x_835_; 
v___x_835_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(v_t_832_, v_leaf_834_);
return v___x_835_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_split_elim___redArg(lean_object* v_t_836_, lean_object* v_split_837_){
_start:
{
lean_object* v___x_838_; 
v___x_838_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(v_t_836_, v_split_837_);
return v___x_838_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_SearchTree_split_elim(lean_object* v_motive__1_839_, lean_object* v_t_840_, lean_object* v_h_841_, lean_object* v_split_842_){
_start:
{
lean_object* v___x_843_; 
v___x_843_ = lp_TensorEngine_TensorEngine_Solver_SearchTree_ctorElim___redArg(v_t_840_, v_split_842_);
return v___x_843_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_infeasibleOk(lean_object* v_rows_844_, lean_object* v_pins_845_, lean_object* v_x_846_, lean_object* v_dual_847_){
_start:
{
lean_object* v___x_848_; lean_object* v_f_849_; uint8_t v___y_851_; uint8_t v___x_857_; 
lean_inc_n(v_dual_847_, 2);
v___x_848_ = lp_TensorEngine_TensorEngine_Solver_combine(v_rows_844_, v_dual_847_);
v_f_849_ = lp_TensorEngine_TensorEngine_Solver_normalize(v___x_848_);
v___x_857_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_dual_847_);
if (v___x_857_ == 0)
{
v___y_851_ = v___x_857_;
goto v___jp_850_;
}
else
{
uint8_t v___x_858_; 
v___x_858_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(v_pins_845_, v_f_849_);
v___y_851_ = v___x_858_;
goto v___jp_850_;
}
v___jp_850_:
{
if (v___y_851_ == 0)
{
lean_dec(v_f_849_);
lean_dec(v_dual_847_);
lean_dec_ref(v_x_846_);
return v___y_851_;
}
else
{
lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; uint8_t v___x_856_; 
v___x_852_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v_rows_844_, v_dual_847_);
v___x_853_ = lp_TensorEngine_TensorEngine_Solver_eval(v_f_849_, v_x_846_);
v___x_854_ = l_Rat_sub(v___x_852_, v___x_853_);
v___x_855_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_856_ = l_Rat_blt(v___x_854_, v___x_855_);
return v___x_856_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_infeasibleOk___boxed(lean_object* v_rows_859_, lean_object* v_pins_860_, lean_object* v_x_861_, lean_object* v_dual_862_){
_start:
{
uint8_t v_res_863_; lean_object* v_r_864_; 
v_res_863_ = lp_TensorEngine_TensorEngine_Solver_infeasibleOk(v_rows_859_, v_pins_860_, v_x_861_, v_dual_862_);
lean_dec(v_pins_860_);
lean_dec(v_rows_859_);
v_r_864_ = lean_box(v_res_863_);
return v_r_864_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_lexLE(lean_object* v_order_865_, lean_object* v_x_866_, lean_object* v_y_867_){
_start:
{
if (lean_obj_tag(v_order_865_) == 0)
{
uint8_t v___x_868_; 
lean_dec_ref(v_y_867_);
lean_dec_ref(v_x_866_);
v___x_868_ = 1;
return v___x_868_;
}
else
{
lean_object* v_head_869_; lean_object* v_tail_870_; lean_object* v___x_871_; lean_object* v___x_872_; uint8_t v___x_873_; 
v_head_869_ = lean_ctor_get(v_order_865_, 0);
lean_inc_n(v_head_869_, 2);
v_tail_870_ = lean_ctor_get(v_order_865_, 1);
lean_inc(v_tail_870_);
lean_dec_ref_known(v_order_865_, 2);
lean_inc_ref(v_x_866_);
v___x_871_ = lean_apply_1(v_x_866_, v_head_869_);
lean_inc_ref(v_y_867_);
v___x_872_ = lean_apply_1(v_y_867_, v_head_869_);
lean_inc_ref(v___x_872_);
lean_inc_ref(v___x_871_);
v___x_873_ = l_Rat_blt(v___x_871_, v___x_872_);
if (v___x_873_ == 0)
{
uint8_t v___x_874_; 
v___x_874_ = l_instDecidableEqRat_decEq(v___x_871_, v___x_872_);
lean_dec_ref(v___x_872_);
lean_dec_ref(v___x_871_);
if (v___x_874_ == 0)
{
lean_dec(v_tail_870_);
lean_dec_ref(v_y_867_);
lean_dec_ref(v_x_866_);
return v___x_874_;
}
else
{
v_order_865_ = v_tail_870_;
goto _start;
}
}
else
{
lean_dec_ref(v___x_872_);
lean_dec_ref(v___x_871_);
lean_dec(v_tail_870_);
lean_dec_ref(v_y_867_);
lean_dec_ref(v_x_866_);
return v___x_873_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_lexLE___boxed(lean_object* v_order_876_, lean_object* v_x_877_, lean_object* v_y_878_){
_start:
{
uint8_t v_res_879_; lean_object* v_r_880_; 
v_res_879_ = lp_TensorEngine_TensorEngine_Solver_lexLE(v_order_876_, v_x_877_, v_y_878_);
v_r_880_ = lean_box(v_res_879_);
return v_r_880_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2(lean_object* v_as_881_, size_t v_i_882_, size_t v_stop_883_, lean_object* v_b_884_){
_start:
{
uint8_t v___x_885_; 
v___x_885_ = lean_usize_dec_eq(v_i_882_, v_stop_883_);
if (v___x_885_ == 0)
{
size_t v___x_886_; size_t v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; 
v___x_886_ = ((size_t)1ULL);
v___x_887_ = lean_usize_sub(v_i_882_, v___x_886_);
v___x_888_ = lean_array_uget_borrowed(v_as_881_, v___x_887_);
lean_inc(v___x_888_);
v___x_889_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_889_, 0, v___x_888_);
lean_ctor_set(v___x_889_, 1, v_b_884_);
v_i_882_ = v___x_887_;
v_b_884_ = v___x_889_;
goto _start;
}
else
{
return v_b_884_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2___boxed(lean_object* v_as_891_, lean_object* v_i_892_, lean_object* v_stop_893_, lean_object* v_b_894_){
_start:
{
size_t v_i_boxed_895_; size_t v_stop_boxed_896_; lean_object* v_res_897_; 
v_i_boxed_895_ = lean_unbox_usize(v_i_892_);
lean_dec(v_i_892_);
v_stop_boxed_896_ = lean_unbox_usize(v_stop_893_);
lean_dec(v_stop_893_);
v_res_897_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2(v_as_891_, v_i_boxed_895_, v_stop_boxed_896_, v_b_894_);
lean_dec_ref(v_as_891_);
return v_res_897_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2(lean_object* v_l_898_, lean_object* v_a_899_, lean_object* v_a_900_, lean_object* v_a_901_){
_start:
{
if (lean_obj_tag(v_a_900_) == 0)
{
lean_dec_ref(v_a_901_);
lean_inc(v_l_898_);
return v_l_898_;
}
else
{
lean_object* v_head_902_; lean_object* v_tail_903_; uint8_t v___x_904_; 
v_head_902_ = lean_ctor_get(v_a_900_, 0);
lean_inc(v_head_902_);
v_tail_903_ = lean_ctor_get(v_a_900_, 1);
lean_inc(v_tail_903_);
lean_dec_ref_known(v_a_900_, 2);
v___x_904_ = lean_nat_dec_eq(v_head_902_, v_a_899_);
if (v___x_904_ == 0)
{
lean_object* v___x_905_; 
v___x_905_ = lean_array_push(v_a_901_, v_head_902_);
v_a_900_ = v_tail_903_;
v_a_901_ = v___x_905_;
goto _start;
}
else
{
lean_object* v___x_907_; lean_object* v___x_908_; uint8_t v___x_909_; 
lean_dec(v_head_902_);
v___x_907_ = lean_array_get_size(v_a_901_);
v___x_908_ = lean_unsigned_to_nat(0u);
v___x_909_ = lean_nat_dec_lt(v___x_908_, v___x_907_);
if (v___x_909_ == 0)
{
lean_dec_ref(v_a_901_);
return v_tail_903_;
}
else
{
size_t v___x_910_; size_t v___x_911_; lean_object* v___x_912_; 
v___x_910_ = lean_usize_of_nat(v___x_907_);
v___x_911_ = ((size_t)0ULL);
v___x_912_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2_spec__2(v_a_901_, v___x_910_, v___x_911_, v_tail_903_);
lean_dec_ref(v_a_901_);
return v___x_912_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2___boxed(lean_object* v_l_913_, lean_object* v_a_914_, lean_object* v_a_915_, lean_object* v_a_916_){
_start:
{
lean_object* v_res_917_; 
v_res_917_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2(v_l_913_, v_a_914_, v_a_915_, v_a_916_);
lean_dec(v_a_914_);
lean_dec(v_l_913_);
return v_res_917_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_searchTreeOk_spec__0(lean_object* v_a_918_, lean_object* v_a_919_){
_start:
{
if (lean_obj_tag(v_a_918_) == 0)
{
lean_object* v___x_920_; 
v___x_920_ = l_List_reverse___redArg(v_a_919_);
return v___x_920_;
}
else
{
lean_object* v_head_921_; lean_object* v_tail_922_; lean_object* v___x_924_; uint8_t v_isShared_925_; uint8_t v_isSharedCheck_931_; 
v_head_921_ = lean_ctor_get(v_a_918_, 0);
v_tail_922_ = lean_ctor_get(v_a_918_, 1);
v_isSharedCheck_931_ = !lean_is_exclusive(v_a_918_);
if (v_isSharedCheck_931_ == 0)
{
v___x_924_ = v_a_918_;
v_isShared_925_ = v_isSharedCheck_931_;
goto v_resetjp_923_;
}
else
{
lean_inc(v_tail_922_);
lean_inc(v_head_921_);
lean_dec(v_a_918_);
v___x_924_ = lean_box(0);
v_isShared_925_ = v_isSharedCheck_931_;
goto v_resetjp_923_;
}
v_resetjp_923_:
{
lean_object* v_fst_926_; lean_object* v___x_928_; 
v_fst_926_ = lean_ctor_get(v_head_921_, 0);
lean_inc(v_fst_926_);
lean_dec(v_head_921_);
if (v_isShared_925_ == 0)
{
lean_ctor_set(v___x_924_, 1, v_a_919_);
lean_ctor_set(v___x_924_, 0, v_fst_926_);
v___x_928_ = v___x_924_;
goto v_reusejp_927_;
}
else
{
lean_object* v_reuseFailAlloc_930_; 
v_reuseFailAlloc_930_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_930_, 0, v_fst_926_);
lean_ctor_set(v_reuseFailAlloc_930_, 1, v_a_919_);
v___x_928_ = v_reuseFailAlloc_930_;
goto v_reusejp_927_;
}
v_reusejp_927_:
{
v_a_918_ = v_tail_922_;
v_a_919_ = v___x_928_;
goto _start;
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1(lean_object* v_certificate_932_, lean_object* v_x_933_){
_start:
{
if (lean_obj_tag(v_x_933_) == 0)
{
uint8_t v___x_934_; 
v___x_934_ = 1;
return v___x_934_;
}
else
{
lean_object* v_head_935_; lean_object* v_tail_936_; lean_object* v_fst_937_; lean_object* v_snd_938_; lean_object* v___x_939_; uint8_t v___x_940_; 
v_head_935_ = lean_ctor_get(v_x_933_, 0);
lean_inc(v_head_935_);
v_tail_936_ = lean_ctor_get(v_x_933_, 1);
lean_inc(v_tail_936_);
lean_dec_ref_known(v_x_933_, 2);
v_fst_937_ = lean_ctor_get(v_head_935_, 0);
lean_inc(v_fst_937_);
v_snd_938_ = lean_ctor_get(v_head_935_, 1);
lean_inc(v_snd_938_);
lean_dec(v_head_935_);
v___x_939_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_certificate_932_, v_fst_937_);
v___x_940_ = l_instDecidableEqRat_decEq(v___x_939_, v_snd_938_);
lean_dec(v_snd_938_);
lean_dec_ref(v___x_939_);
if (v___x_940_ == 0)
{
lean_dec(v_tail_936_);
return v___x_940_;
}
else
{
v_x_933_ = v_tail_936_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1___boxed(lean_object* v_certificate_942_, lean_object* v_x_943_){
_start:
{
uint8_t v_res_944_; lean_object* v_r_945_; 
v_res_944_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1(v_certificate_942_, v_x_943_);
lean_dec_ref(v_certificate_942_);
v_r_945_ = lean_box(v_res_944_);
return v_r_945_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchTreeOk(lean_object* v_ds_948_, lean_object* v_pins_949_, lean_object* v_pinValues_950_, lean_object* v_objectives_951_, lean_object* v_x_952_, lean_object* v_x_953_, lean_object* v_x_954_, lean_object* v_x_955_, lean_object* v_x_956_){
_start:
{
lean_object* v_zero_957_; uint8_t v_isZero_958_; 
v_zero_957_ = lean_unsigned_to_nat(0u);
v_isZero_958_ = lean_nat_dec_eq(v_x_952_, v_zero_957_);
if (v_isZero_958_ == 1)
{
uint8_t v___x_959_; 
lean_dec_ref(v_x_956_);
lean_dec(v_x_955_);
lean_dec(v_x_954_);
lean_dec(v_pinValues_950_);
v___x_959_ = 0;
return v___x_959_;
}
else
{
if (lean_obj_tag(v_x_956_) == 0)
{
lean_object* v_certificate_960_; lean_object* v_rows_961_; lean_object* v_baseRowCount_962_; lean_object* v_pins_963_; lean_object* v_steps_964_; lean_object* v_infeasible_965_; uint8_t v___y_967_; uint8_t v___x_980_; 
lean_dec(v_x_954_);
v_certificate_960_ = lean_ctor_get(v_x_956_, 0);
lean_inc_ref(v_certificate_960_);
lean_dec_ref_known(v_x_956_, 1);
v_rows_961_ = lean_ctor_get(v_certificate_960_, 1);
v_baseRowCount_962_ = lean_ctor_get(v_certificate_960_, 2);
v_pins_963_ = lean_ctor_get(v_certificate_960_, 3);
v_steps_964_ = lean_ctor_get(v_certificate_960_, 5);
v_infeasible_965_ = lean_ctor_get(v_certificate_960_, 8);
v___x_980_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_pruningCheck_spec__0(v_rows_961_, v_x_955_);
if (v___x_980_ == 0)
{
v___y_967_ = v___x_980_;
goto v___jp_966_;
}
else
{
uint8_t v___x_981_; 
v___x_981_ = lean_nat_dec_eq(v_baseRowCount_962_, v_x_953_);
v___y_967_ = v___x_981_;
goto v___jp_966_;
}
v___jp_966_:
{
if (v___y_967_ == 0)
{
lean_dec_ref(v_certificate_960_);
lean_dec(v_x_955_);
lean_dec(v_pinValues_950_);
return v___y_967_;
}
else
{
uint8_t v___x_968_; 
v___x_968_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_pins_963_, v_pins_949_);
if (v___x_968_ == 0)
{
lean_dec_ref(v_certificate_960_);
lean_dec(v_x_955_);
lean_dec(v_pinValues_950_);
return v___x_968_;
}
else
{
lean_object* v___x_969_; lean_object* v___x_970_; uint8_t v___x_971_; 
v___x_969_ = lean_box(0);
lean_inc(v_pinValues_950_);
v___x_970_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_searchTreeOk_spec__0(v_pinValues_950_, v___x_969_);
v___x_971_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_pins_963_, v___x_970_);
lean_dec(v___x_970_);
if (v___x_971_ == 0)
{
lean_dec_ref(v_certificate_960_);
lean_dec(v_x_955_);
lean_dec(v_pinValues_950_);
return v___x_971_;
}
else
{
uint8_t v___x_972_; 
v___x_972_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__1(v_certificate_960_, v_pinValues_950_);
if (v___x_972_ == 0)
{
lean_dec_ref(v_certificate_960_);
lean_dec(v_x_955_);
return v___x_972_;
}
else
{
uint8_t v___x_973_; 
v___x_973_ = l_List_isEmpty___redArg(v_infeasible_965_);
if (v___x_973_ == 0)
{
uint8_t v___x_974_; 
lean_inc(v_infeasible_965_);
v___x_974_ = l_List_isEmpty___redArg(v_steps_964_);
if (v___x_974_ == 0)
{
lean_dec(v_infeasible_965_);
lean_dec_ref(v_certificate_960_);
lean_dec(v_x_955_);
return v___x_974_;
}
else
{
lean_object* v___x_975_; uint8_t v___x_976_; 
v___x_975_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_975_, 0, v_certificate_960_);
v___x_976_ = lp_TensorEngine_TensorEngine_Solver_infeasibleOk(v_x_955_, v_pins_949_, v___x_975_, v_infeasible_965_);
lean_dec(v_x_955_);
return v___x_976_;
}
}
else
{
lean_object* v___x_977_; uint8_t v___x_978_; 
lean_dec(v_x_955_);
lean_inc_ref(v_certificate_960_);
v___x_977_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_certificate_960_);
v___x_978_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v___x_977_, v_objectives_951_);
lean_dec(v___x_977_);
if (v___x_978_ == 0)
{
lean_dec_ref(v_certificate_960_);
return v___x_978_;
}
else
{
uint8_t v___x_979_; 
v___x_979_ = lp_TensorEngine_TensorEngine_Solver_check(v_certificate_960_);
return v___x_979_;
}
}
}
}
}
}
}
}
else
{
lean_object* v_disjunction_982_; lean_object* v_children_983_; uint8_t v___x_984_; 
v_disjunction_982_ = lean_ctor_get(v_x_956_, 0);
lean_inc(v_disjunction_982_);
v_children_983_ = lean_ctor_get(v_x_956_, 1);
lean_inc(v_children_983_);
lean_dec_ref_known(v_x_956_, 2);
v___x_984_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_disjunction_982_, v_x_954_);
if (v___x_984_ == 0)
{
lean_dec(v_children_983_);
lean_dec(v_disjunction_982_);
lean_dec(v_x_955_);
lean_dec(v_x_954_);
lean_dec(v_pinValues_950_);
return v___x_984_;
}
else
{
lean_object* v___x_985_; 
lean_inc(v_disjunction_982_);
v___x_985_ = l_List_get_x3fInternal___redArg(v_ds_948_, v_disjunction_982_);
if (lean_obj_tag(v___x_985_) == 0)
{
lean_dec(v_children_983_);
lean_dec(v_disjunction_982_);
lean_dec(v_x_955_);
lean_dec(v_x_954_);
lean_dec(v_pinValues_950_);
return v_isZero_958_;
}
else
{
lean_object* v_val_986_; lean_object* v___x_987_; lean_object* v___x_988_; uint8_t v___x_989_; 
v_val_986_ = lean_ctor_get(v___x_985_, 0);
lean_inc(v_val_986_);
lean_dec_ref_known(v___x_985_, 1);
v___x_987_ = l_List_lengthTR___redArg(v_children_983_);
v___x_988_ = l_List_lengthTR___redArg(v_val_986_);
v___x_989_ = lean_nat_dec_eq(v___x_987_, v___x_988_);
lean_dec(v___x_987_);
if (v___x_989_ == 0)
{
lean_dec(v___x_988_);
lean_dec(v_val_986_);
lean_dec(v_children_983_);
lean_dec(v_disjunction_982_);
lean_dec(v_x_955_);
lean_dec(v_x_954_);
lean_dec(v_pinValues_950_);
return v___x_989_;
}
else
{
lean_object* v_one_990_; lean_object* v_n_991_; lean_object* v___x_992_; uint8_t v___x_993_; 
v_one_990_ = lean_unsigned_to_nat(1u);
v_n_991_ = lean_nat_sub(v_x_952_, v_one_990_);
v___x_992_ = l_List_range(v___x_988_);
v___x_993_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3(v_val_986_, v_children_983_, v_x_954_, v_disjunction_982_, v_x_955_, v_ds_948_, v_pins_949_, v_pinValues_950_, v_objectives_951_, v_n_991_, v_x_953_, v___x_992_);
lean_dec(v_n_991_);
lean_dec(v_disjunction_982_);
lean_dec(v_children_983_);
lean_dec(v_val_986_);
return v___x_993_;
}
}
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3(lean_object* v_val_994_, lean_object* v_children_995_, lean_object* v_x_996_, lean_object* v_disjunction_997_, lean_object* v_x_998_, lean_object* v_ds_999_, lean_object* v_pins_1000_, lean_object* v_pinValues_1001_, lean_object* v_objectives_1002_, lean_object* v_n_1003_, lean_object* v_x_1004_, lean_object* v_x_1005_){
_start:
{
if (lean_obj_tag(v_x_1005_) == 0)
{
uint8_t v___x_1006_; 
lean_dec(v_pinValues_1001_);
lean_dec(v_x_998_);
lean_dec(v_x_996_);
v___x_1006_ = 1;
return v___x_1006_;
}
else
{
lean_object* v_head_1007_; lean_object* v_tail_1008_; lean_object* v___x_1010_; uint8_t v_isShared_1011_; uint8_t v_isSharedCheck_1027_; 
v_head_1007_ = lean_ctor_get(v_x_1005_, 0);
v_tail_1008_ = lean_ctor_get(v_x_1005_, 1);
v_isSharedCheck_1027_ = !lean_is_exclusive(v_x_1005_);
if (v_isSharedCheck_1027_ == 0)
{
v___x_1010_ = v_x_1005_;
v_isShared_1011_ = v_isSharedCheck_1027_;
goto v_resetjp_1009_;
}
else
{
lean_inc(v_tail_1008_);
lean_inc(v_head_1007_);
lean_dec(v_x_1005_);
v___x_1010_ = lean_box(0);
v_isShared_1011_ = v_isSharedCheck_1027_;
goto v_resetjp_1009_;
}
v_resetjp_1009_:
{
lean_object* v___x_1012_; 
lean_inc(v_head_1007_);
v___x_1012_ = l_List_get_x3fInternal___redArg(v_val_994_, v_head_1007_);
if (lean_obj_tag(v___x_1012_) == 1)
{
lean_object* v_val_1013_; lean_object* v___x_1014_; 
v_val_1013_ = lean_ctor_get(v___x_1012_, 0);
lean_inc(v_val_1013_);
lean_dec_ref_known(v___x_1012_, 1);
v___x_1014_ = l_List_get_x3fInternal___redArg(v_children_995_, v_head_1007_);
if (lean_obj_tag(v___x_1014_) == 1)
{
lean_object* v_val_1015_; lean_object* v___x_1016_; lean_object* v___x_1017_; lean_object* v___x_1018_; lean_object* v___x_1020_; 
v_val_1015_ = lean_ctor_get(v___x_1014_, 0);
lean_inc(v_val_1015_);
lean_dec_ref_known(v___x_1014_, 1);
v___x_1016_ = ((lean_object*)(lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0));
lean_inc(v_x_996_);
v___x_1017_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00TensorEngine_Solver_searchTreeOk_spec__2(v_x_996_, v_disjunction_997_, v_x_996_, v___x_1016_);
v___x_1018_ = lean_box(0);
if (v_isShared_1011_ == 0)
{
lean_ctor_set(v___x_1010_, 1, v___x_1018_);
lean_ctor_set(v___x_1010_, 0, v_val_1013_);
v___x_1020_ = v___x_1010_;
goto v_reusejp_1019_;
}
else
{
lean_object* v_reuseFailAlloc_1024_; 
v_reuseFailAlloc_1024_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1024_, 0, v_val_1013_);
lean_ctor_set(v_reuseFailAlloc_1024_, 1, v___x_1018_);
v___x_1020_ = v_reuseFailAlloc_1024_;
goto v_reusejp_1019_;
}
v_reusejp_1019_:
{
lean_object* v___x_1021_; uint8_t v___x_1022_; 
lean_inc(v_x_998_);
v___x_1021_ = l_List_appendTR___redArg(v_x_998_, v___x_1020_);
lean_inc(v_pinValues_1001_);
v___x_1022_ = lp_TensorEngine_TensorEngine_Solver_searchTreeOk(v_ds_999_, v_pins_1000_, v_pinValues_1001_, v_objectives_1002_, v_n_1003_, v_x_1004_, v___x_1017_, v___x_1021_, v_val_1015_);
if (v___x_1022_ == 0)
{
lean_dec(v_tail_1008_);
lean_dec(v_pinValues_1001_);
lean_dec(v_x_998_);
lean_dec(v_x_996_);
return v___x_1022_;
}
else
{
v_x_1005_ = v_tail_1008_;
goto _start;
}
}
}
else
{
uint8_t v___x_1025_; 
lean_dec(v___x_1014_);
lean_dec(v_val_1013_);
lean_del_object(v___x_1010_);
lean_dec(v_tail_1008_);
lean_dec(v_pinValues_1001_);
lean_dec(v_x_998_);
lean_dec(v_x_996_);
v___x_1025_ = 0;
return v___x_1025_;
}
}
else
{
uint8_t v___x_1026_; 
lean_dec(v___x_1012_);
lean_del_object(v___x_1010_);
lean_dec(v_tail_1008_);
lean_dec(v_head_1007_);
lean_dec(v_pinValues_1001_);
lean_dec(v_x_998_);
lean_dec(v_x_996_);
v___x_1026_ = 0;
return v___x_1026_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___boxed(lean_object* v_val_1028_, lean_object* v_children_1029_, lean_object* v_x_1030_, lean_object* v_disjunction_1031_, lean_object* v_x_1032_, lean_object* v_ds_1033_, lean_object* v_pins_1034_, lean_object* v_pinValues_1035_, lean_object* v_objectives_1036_, lean_object* v_n_1037_, lean_object* v_x_1038_, lean_object* v_x_1039_){
_start:
{
uint8_t v_res_1040_; lean_object* v_r_1041_; 
v_res_1040_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3(v_val_1028_, v_children_1029_, v_x_1030_, v_disjunction_1031_, v_x_1032_, v_ds_1033_, v_pins_1034_, v_pinValues_1035_, v_objectives_1036_, v_n_1037_, v_x_1038_, v_x_1039_);
lean_dec(v_x_1038_);
lean_dec(v_n_1037_);
lean_dec(v_objectives_1036_);
lean_dec(v_pins_1034_);
lean_dec(v_ds_1033_);
lean_dec(v_disjunction_1031_);
lean_dec(v_children_1029_);
lean_dec(v_val_1028_);
v_r_1041_ = lean_box(v_res_1040_);
return v_r_1041_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchTreeOk___boxed(lean_object* v_ds_1042_, lean_object* v_pins_1043_, lean_object* v_pinValues_1044_, lean_object* v_objectives_1045_, lean_object* v_x_1046_, lean_object* v_x_1047_, lean_object* v_x_1048_, lean_object* v_x_1049_, lean_object* v_x_1050_){
_start:
{
uint8_t v_res_1051_; lean_object* v_r_1052_; 
v_res_1051_ = lp_TensorEngine_TensorEngine_Solver_searchTreeOk(v_ds_1042_, v_pins_1043_, v_pinValues_1044_, v_objectives_1045_, v_x_1046_, v_x_1047_, v_x_1048_, v_x_1049_, v_x_1050_);
lean_dec(v_x_1047_);
lean_dec(v_x_1046_);
lean_dec(v_objectives_1045_);
lean_dec(v_pins_1043_);
lean_dec(v_ds_1042_);
v_r_1052_ = lean_box(v_res_1051_);
return v_r_1052_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(lean_object* v_r_1053_, lean_object* v_x_1054_){
_start:
{
lean_object* v_form_1055_; lean_object* v_bound_1056_; lean_object* v___x_1057_; uint8_t v___x_1058_; 
v_form_1055_ = lean_ctor_get(v_r_1053_, 0);
lean_inc(v_form_1055_);
v_bound_1056_ = lean_ctor_get(v_r_1053_, 1);
lean_inc_ref(v_bound_1056_);
lean_dec_ref(v_r_1053_);
v___x_1057_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1055_, v_x_1054_);
v___x_1058_ = l_Rat_instDecidableLe(v___x_1057_, v_bound_1056_);
return v___x_1058_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchHoldsAt___boxed(lean_object* v_r_1059_, lean_object* v_x_1060_){
_start:
{
uint8_t v_res_1061_; lean_object* v_r_1062_; 
v_res_1061_ = lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(v_r_1059_, v_x_1060_);
v_r_1062_ = lean_box(v_res_1061_);
return v_r_1062_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0(lean_object* v_x_1063_, lean_object* v_x_1064_){
_start:
{
if (lean_obj_tag(v_x_1064_) == 0)
{
uint8_t v___x_1065_; 
lean_dec_ref(v_x_1063_);
v___x_1065_ = 0;
return v___x_1065_;
}
else
{
lean_object* v_head_1066_; lean_object* v_tail_1067_; uint8_t v___x_1068_; 
v_head_1066_ = lean_ctor_get(v_x_1064_, 0);
lean_inc(v_head_1066_);
v_tail_1067_ = lean_ctor_get(v_x_1064_, 1);
lean_inc(v_tail_1067_);
lean_dec_ref_known(v_x_1064_, 2);
lean_inc_ref(v_x_1063_);
v___x_1068_ = lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(v_head_1066_, v_x_1063_);
if (v___x_1068_ == 0)
{
v_x_1064_ = v_tail_1067_;
goto _start;
}
else
{
lean_dec(v_tail_1067_);
lean_dec_ref(v_x_1063_);
return v___x_1068_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___boxed(lean_object* v_x_1070_, lean_object* v_x_1071_){
_start:
{
uint8_t v_res_1072_; lean_object* v_r_1073_; 
v_res_1072_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0(v_x_1070_, v_x_1071_);
v_r_1073_ = lean_box(v_res_1072_);
return v_r_1073_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1(lean_object* v_x_1074_, lean_object* v_x_1075_){
_start:
{
if (lean_obj_tag(v_x_1075_) == 0)
{
uint8_t v___x_1076_; 
lean_dec_ref(v_x_1074_);
v___x_1076_ = 1;
return v___x_1076_;
}
else
{
lean_object* v_head_1077_; lean_object* v_tail_1078_; uint8_t v___x_1079_; 
v_head_1077_ = lean_ctor_get(v_x_1075_, 0);
lean_inc(v_head_1077_);
v_tail_1078_ = lean_ctor_get(v_x_1075_, 1);
lean_inc(v_tail_1078_);
lean_dec_ref_known(v_x_1075_, 2);
lean_inc_ref(v_x_1074_);
v___x_1079_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0(v_x_1074_, v_head_1077_);
if (v___x_1079_ == 0)
{
lean_dec(v_tail_1078_);
lean_dec_ref(v_x_1074_);
return v___x_1079_;
}
else
{
v_x_1075_ = v_tail_1078_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___boxed(lean_object* v_x_1081_, lean_object* v_x_1082_){
_start:
{
uint8_t v_res_1083_; lean_object* v_r_1084_; 
v_res_1083_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1(v_x_1081_, v_x_1082_);
v_r_1084_ = lean_box(v_res_1083_);
return v_r_1084_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchDisjOk(lean_object* v_ds_1085_, lean_object* v_x_1086_){
_start:
{
uint8_t v___x_1087_; 
v___x_1087_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1(v_x_1086_, v_ds_1085_);
return v___x_1087_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchDisjOk___boxed(lean_object* v_ds_1088_, lean_object* v_x_1089_){
_start:
{
uint8_t v_res_1090_; lean_object* v_r_1091_; 
v_res_1090_ = lp_TensorEngine_TensorEngine_Solver_searchDisjOk(v_ds_1088_, v_x_1089_);
v_r_1091_ = lean_box(v_res_1090_);
return v_r_1091_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_leavesLE(lean_object* v_objectives_1092_, lean_object* v_result_1093_, lean_object* v_x_1094_, lean_object* v_x_1095_){
_start:
{
lean_object* v_zero_1096_; uint8_t v_isZero_1097_; 
v_zero_1096_ = lean_unsigned_to_nat(0u);
v_isZero_1097_ = lean_nat_dec_eq(v_x_1094_, v_zero_1096_);
if (v_isZero_1097_ == 1)
{
uint8_t v___x_1098_; 
lean_dec_ref(v_x_1095_);
lean_dec_ref(v_result_1093_);
lean_dec(v_objectives_1092_);
v___x_1098_ = 0;
return v___x_1098_;
}
else
{
if (lean_obj_tag(v_x_1095_) == 0)
{
lean_object* v_certificate_1099_; lean_object* v_infeasible_1100_; uint8_t v___x_1101_; 
v_certificate_1099_ = lean_ctor_get(v_x_1095_, 0);
lean_inc_ref(v_certificate_1099_);
lean_dec_ref_known(v_x_1095_, 1);
v_infeasible_1100_ = lean_ctor_get(v_certificate_1099_, 8);
v___x_1101_ = l_List_isEmpty___redArg(v_infeasible_1100_);
if (v___x_1101_ == 0)
{
uint8_t v___x_1102_; 
lean_dec_ref(v_certificate_1099_);
lean_dec_ref(v_result_1093_);
lean_dec(v_objectives_1092_);
v___x_1102_ = 1;
return v___x_1102_;
}
else
{
lean_object* v___x_1103_; uint8_t v___x_1104_; 
v___x_1103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_1103_, 0, v_certificate_1099_);
v___x_1104_ = lp_TensorEngine_TensorEngine_Solver_lexLE(v_objectives_1092_, v___x_1103_, v_result_1093_);
return v___x_1104_;
}
}
else
{
lean_object* v_children_1105_; lean_object* v_one_1106_; lean_object* v_n_1107_; uint8_t v___x_1108_; 
v_children_1105_ = lean_ctor_get(v_x_1095_, 1);
lean_inc(v_children_1105_);
lean_dec_ref_known(v_x_1095_, 2);
v_one_1106_ = lean_unsigned_to_nat(1u);
v_n_1107_ = lean_nat_sub(v_x_1094_, v_one_1106_);
v___x_1108_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0(v_objectives_1092_, v_result_1093_, v_n_1107_, v_children_1105_);
lean_dec(v_n_1107_);
return v___x_1108_;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0(lean_object* v_objectives_1109_, lean_object* v_result_1110_, lean_object* v_n_1111_, lean_object* v_x_1112_){
_start:
{
if (lean_obj_tag(v_x_1112_) == 0)
{
uint8_t v___x_1113_; 
lean_dec_ref(v_result_1110_);
lean_dec(v_objectives_1109_);
v___x_1113_ = 1;
return v___x_1113_;
}
else
{
lean_object* v_head_1114_; lean_object* v_tail_1115_; uint8_t v___x_1116_; 
v_head_1114_ = lean_ctor_get(v_x_1112_, 0);
lean_inc(v_head_1114_);
v_tail_1115_ = lean_ctor_get(v_x_1112_, 1);
lean_inc(v_tail_1115_);
lean_dec_ref_known(v_x_1112_, 2);
lean_inc_ref(v_result_1110_);
lean_inc(v_objectives_1109_);
v___x_1116_ = lp_TensorEngine_TensorEngine_Solver_leavesLE(v_objectives_1109_, v_result_1110_, v_n_1111_, v_head_1114_);
if (v___x_1116_ == 0)
{
lean_dec(v_tail_1115_);
lean_dec_ref(v_result_1110_);
lean_dec(v_objectives_1109_);
return v___x_1116_;
}
else
{
v_x_1112_ = v_tail_1115_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0___boxed(lean_object* v_objectives_1118_, lean_object* v_result_1119_, lean_object* v_n_1120_, lean_object* v_x_1121_){
_start:
{
uint8_t v_res_1122_; lean_object* v_r_1123_; 
v_res_1122_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_leavesLE_spec__0(v_objectives_1118_, v_result_1119_, v_n_1120_, v_x_1121_);
lean_dec(v_n_1120_);
v_r_1123_ = lean_box(v_res_1122_);
return v_r_1123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_leavesLE___boxed(lean_object* v_objectives_1124_, lean_object* v_result_1125_, lean_object* v_x_1126_, lean_object* v_x_1127_){
_start:
{
uint8_t v_res_1128_; lean_object* v_r_1129_; 
v_res_1128_ = lp_TensorEngine_TensorEngine_Solver_leavesLE(v_objectives_1124_, v_result_1125_, v_x_1126_, v_x_1127_);
lean_dec(v_x_1126_);
v_r_1129_ = lean_box(v_res_1128_);
return v_r_1129_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves(lean_object* v_x_1130_, lean_object* v_x_1131_){
_start:
{
lean_object* v_zero_1132_; uint8_t v_isZero_1133_; 
v_zero_1132_ = lean_unsigned_to_nat(0u);
v_isZero_1133_ = lean_nat_dec_eq(v_x_1130_, v_zero_1132_);
if (v_isZero_1133_ == 1)
{
uint8_t v___x_1134_; 
v___x_1134_ = 0;
return v___x_1134_;
}
else
{
if (lean_obj_tag(v_x_1131_) == 0)
{
lean_object* v_certificate_1135_; lean_object* v_infeasible_1136_; uint8_t v___x_1137_; 
v_certificate_1135_ = lean_ctor_get(v_x_1131_, 0);
v_infeasible_1136_ = lean_ctor_get(v_certificate_1135_, 8);
v___x_1137_ = l_List_isEmpty___redArg(v_infeasible_1136_);
if (v___x_1137_ == 0)
{
uint8_t v___x_1138_; 
v___x_1138_ = 1;
return v___x_1138_;
}
else
{
return v_isZero_1133_;
}
}
else
{
lean_object* v_children_1139_; lean_object* v_one_1140_; lean_object* v_n_1141_; uint8_t v___x_1142_; 
v_children_1139_ = lean_ctor_get(v_x_1131_, 1);
v_one_1140_ = lean_unsigned_to_nat(1u);
v_n_1141_ = lean_nat_sub(v_x_1130_, v_one_1140_);
v___x_1142_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0(v_n_1141_, v_children_1139_);
lean_dec(v_n_1141_);
return v___x_1142_;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0(lean_object* v_n_1143_, lean_object* v_x_1144_){
_start:
{
if (lean_obj_tag(v_x_1144_) == 0)
{
uint8_t v___x_1145_; 
v___x_1145_ = 1;
return v___x_1145_;
}
else
{
lean_object* v_head_1146_; lean_object* v_tail_1147_; uint8_t v___x_1148_; 
v_head_1146_ = lean_ctor_get(v_x_1144_, 0);
v_tail_1147_ = lean_ctor_get(v_x_1144_, 1);
v___x_1148_ = lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves(v_n_1143_, v_head_1146_);
if (v___x_1148_ == 0)
{
return v___x_1148_;
}
else
{
v_x_1144_ = v_tail_1147_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0___boxed(lean_object* v_n_1150_, lean_object* v_x_1151_){
_start:
{
uint8_t v_res_1152_; lean_object* v_r_1153_; 
v_res_1152_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_noFeasibleLeaves_spec__0(v_n_1150_, v_x_1151_);
lean_dec(v_x_1151_);
lean_dec(v_n_1150_);
v_r_1153_ = lean_box(v_res_1152_);
return v_r_1153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves___boxed(lean_object* v_x_1154_, lean_object* v_x_1155_){
_start:
{
uint8_t v_res_1156_; lean_object* v_r_1157_; 
v_res_1156_ = lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves(v_x_1154_, v_x_1155_);
lean_dec_ref(v_x_1155_);
lean_dec(v_x_1154_);
v_r_1157_ = lean_box(v_res_1156_);
return v_r_1157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0(lean_object* v_val_1158_, lean_object* v_x_1159_){
_start:
{
lean_object* v___x_1160_; lean_object* v___x_1161_; 
v___x_1160_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1161_ = l_List_getD___redArg(v_val_1158_, v_x_1159_, v___x_1160_);
return v___x_1161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0___boxed(lean_object* v_val_1162_, lean_object* v_x_1163_){
_start:
{
lean_object* v_res_1164_; 
v_res_1164_ = lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0(v_val_1162_, v_x_1163_);
lean_dec(v_val_1162_);
return v_res_1164_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1(lean_object* v_val_1165_, lean_object* v_x_1166_){
_start:
{
if (lean_obj_tag(v_x_1166_) == 0)
{
uint8_t v___x_1167_; 
lean_dec(v_val_1165_);
v___x_1167_ = 1;
return v___x_1167_;
}
else
{
lean_object* v_head_1168_; lean_object* v_tail_1169_; lean_object* v___f_1170_; uint8_t v___x_1171_; 
v_head_1168_ = lean_ctor_get(v_x_1166_, 0);
lean_inc(v_head_1168_);
v_tail_1169_ = lean_ctor_get(v_x_1166_, 1);
lean_inc(v_tail_1169_);
lean_dec_ref_known(v_x_1166_, 2);
lean_inc(v_val_1165_);
v___f_1170_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1170_, 0, v_val_1165_);
v___x_1171_ = lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(v_head_1168_, v___f_1170_);
if (v___x_1171_ == 0)
{
lean_dec(v_tail_1169_);
lean_dec(v_val_1165_);
return v___x_1171_;
}
else
{
v_x_1166_ = v_tail_1169_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1___boxed(lean_object* v_val_1173_, lean_object* v_x_1174_){
_start:
{
uint8_t v_res_1175_; lean_object* v_r_1176_; 
v_res_1175_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1(v_val_1173_, v_x_1174_);
v_r_1176_ = lean_box(v_res_1175_);
return v_r_1176_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2(lean_object* v_val_1177_, lean_object* v_x_1178_){
_start:
{
if (lean_obj_tag(v_x_1178_) == 0)
{
uint8_t v___x_1179_; 
lean_dec(v_val_1177_);
v___x_1179_ = 0;
return v___x_1179_;
}
else
{
lean_object* v_head_1180_; lean_object* v_tail_1181_; lean_object* v___f_1182_; uint8_t v___x_1183_; 
v_head_1180_ = lean_ctor_get(v_x_1178_, 0);
lean_inc(v_head_1180_);
v_tail_1181_ = lean_ctor_get(v_x_1178_, 1);
lean_inc(v_tail_1181_);
lean_dec_ref_known(v_x_1178_, 2);
lean_inc(v_val_1177_);
v___f_1182_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1182_, 0, v_val_1177_);
v___x_1183_ = lp_TensorEngine_TensorEngine_Solver_searchHoldsAt(v_head_1180_, v___f_1182_);
if (v___x_1183_ == 0)
{
v_x_1178_ = v_tail_1181_;
goto _start;
}
else
{
lean_dec(v_tail_1181_);
lean_dec(v_val_1177_);
return v___x_1183_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2___boxed(lean_object* v_val_1185_, lean_object* v_x_1186_){
_start:
{
uint8_t v_res_1187_; lean_object* v_r_1188_; 
v_res_1187_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2(v_val_1185_, v_x_1186_);
v_r_1188_ = lean_box(v_res_1187_);
return v_r_1188_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2(lean_object* v_val_1189_, lean_object* v_x_1190_){
_start:
{
if (lean_obj_tag(v_x_1190_) == 0)
{
uint8_t v___x_1191_; 
lean_dec(v_val_1189_);
v___x_1191_ = 1;
return v___x_1191_;
}
else
{
lean_object* v_head_1192_; lean_object* v_tail_1193_; uint8_t v___x_1194_; 
v_head_1192_ = lean_ctor_get(v_x_1190_, 0);
lean_inc(v_head_1192_);
v_tail_1193_ = lean_ctor_get(v_x_1190_, 1);
lean_inc(v_tail_1193_);
lean_dec_ref_known(v_x_1190_, 2);
lean_inc(v_val_1189_);
v___x_1194_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_searchDisjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2_spec__2(v_val_1189_, v_head_1192_);
if (v___x_1194_ == 0)
{
lean_dec(v_tail_1193_);
lean_dec(v_val_1189_);
return v___x_1194_;
}
else
{
v_x_1190_ = v_tail_1193_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2___boxed(lean_object* v_val_1196_, lean_object* v_x_1197_){
_start:
{
uint8_t v_res_1198_; lean_object* v_r_1199_; 
v_res_1198_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2(v_val_1196_, v_x_1197_);
v_r_1199_ = lean_box(v_res_1198_);
return v_r_1199_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0(lean_object* v_val_1200_, lean_object* v_x_1201_){
_start:
{
if (lean_obj_tag(v_x_1201_) == 0)
{
uint8_t v___x_1202_; 
v___x_1202_ = 1;
return v___x_1202_;
}
else
{
lean_object* v_head_1203_; lean_object* v_tail_1204_; lean_object* v_fst_1205_; lean_object* v_snd_1206_; lean_object* v___x_1207_; lean_object* v___x_1208_; uint8_t v___x_1209_; 
v_head_1203_ = lean_ctor_get(v_x_1201_, 0);
lean_inc(v_head_1203_);
v_tail_1204_ = lean_ctor_get(v_x_1201_, 1);
lean_inc(v_tail_1204_);
lean_dec_ref_known(v_x_1201_, 2);
v_fst_1205_ = lean_ctor_get(v_head_1203_, 0);
lean_inc(v_fst_1205_);
v_snd_1206_ = lean_ctor_get(v_head_1203_, 1);
lean_inc(v_snd_1206_);
lean_dec(v_head_1203_);
v___x_1207_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1208_ = l_List_getD___redArg(v_val_1200_, v_fst_1205_, v___x_1207_);
v___x_1209_ = l_instDecidableEqRat_decEq(v___x_1208_, v_snd_1206_);
lean_dec(v_snd_1206_);
lean_dec(v___x_1208_);
if (v___x_1209_ == 0)
{
lean_dec(v_tail_1204_);
return v___x_1209_;
}
else
{
v_x_1201_ = v_tail_1204_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0___boxed(lean_object* v_val_1211_, lean_object* v_x_1212_){
_start:
{
uint8_t v_res_1213_; lean_object* v_r_1214_; 
v_res_1213_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0(v_val_1211_, v_x_1212_);
lean_dec(v_val_1211_);
v_r_1214_ = lean_box(v_res_1213_);
return v_r_1214_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_searchCheck(lean_object* v_s_1215_){
_start:
{
lean_object* v___y_1217_; lean_object* v___y_1218_; lean_object* v___y_1219_; lean_object* v___y_1220_; lean_object* v___y_1221_; uint8_t v___y_1222_; lean_object* v_rows_1226_; lean_object* v_pins_1227_; lean_object* v_pinValues_1228_; lean_object* v_objectives_1229_; lean_object* v_disjunctions_1230_; lean_object* v_tree_1231_; lean_object* v_result_1232_; uint8_t v___y_1234_; lean_object* v___x_1241_; lean_object* v___x_1242_; uint8_t v___x_1243_; 
v_rows_1226_ = lean_ctor_get(v_s_1215_, 0);
lean_inc(v_rows_1226_);
v_pins_1227_ = lean_ctor_get(v_s_1215_, 1);
lean_inc(v_pins_1227_);
v_pinValues_1228_ = lean_ctor_get(v_s_1215_, 2);
lean_inc_n(v_pinValues_1228_, 2);
v_objectives_1229_ = lean_ctor_get(v_s_1215_, 3);
lean_inc(v_objectives_1229_);
v_disjunctions_1230_ = lean_ctor_get(v_s_1215_, 4);
lean_inc(v_disjunctions_1230_);
v_tree_1231_ = lean_ctor_get(v_s_1215_, 5);
lean_inc_ref(v_tree_1231_);
v_result_1232_ = lean_ctor_get(v_s_1215_, 6);
lean_inc(v_result_1232_);
lean_dec_ref(v_s_1215_);
v___x_1241_ = lean_box(0);
v___x_1242_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_searchTreeOk_spec__0(v_pinValues_1228_, v___x_1241_);
v___x_1243_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_pins_1227_, v___x_1242_);
lean_dec(v___x_1242_);
if (v___x_1243_ == 0)
{
lean_dec(v_pins_1227_);
v___y_1234_ = v___x_1243_;
goto v___jp_1233_;
}
else
{
lean_object* v___x_1244_; lean_object* v___x_1245_; lean_object* v___x_1246_; lean_object* v___x_1247_; uint8_t v___x_1248_; 
v___x_1244_ = lean_unsigned_to_nat(1000u);
v___x_1245_ = l_List_lengthTR___redArg(v_rows_1226_);
v___x_1246_ = l_List_lengthTR___redArg(v_disjunctions_1230_);
v___x_1247_ = l_List_range(v___x_1246_);
lean_inc_ref(v_tree_1231_);
lean_inc(v_rows_1226_);
lean_inc(v_pinValues_1228_);
v___x_1248_ = lp_TensorEngine_TensorEngine_Solver_searchTreeOk(v_disjunctions_1230_, v_pins_1227_, v_pinValues_1228_, v_objectives_1229_, v___x_1244_, v___x_1245_, v___x_1247_, v_rows_1226_, v_tree_1231_);
lean_dec(v___x_1245_);
lean_dec(v_pins_1227_);
v___y_1234_ = v___x_1248_;
goto v___jp_1233_;
}
v___jp_1216_:
{
if (v___y_1222_ == 0)
{
lean_dec_ref(v___y_1221_);
lean_dec(v___y_1220_);
lean_dec(v___y_1219_);
lean_dec(v___y_1218_);
lean_dec_ref(v___y_1217_);
return v___y_1222_;
}
else
{
uint8_t v___x_1223_; 
v___x_1223_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__0(v___y_1220_, v___y_1218_);
lean_dec(v___y_1220_);
if (v___x_1223_ == 0)
{
lean_dec_ref(v___y_1221_);
lean_dec(v___y_1219_);
lean_dec_ref(v___y_1217_);
return v___x_1223_;
}
else
{
lean_object* v___x_1224_; uint8_t v___x_1225_; 
v___x_1224_ = lean_unsigned_to_nat(1000u);
v___x_1225_ = lp_TensorEngine_TensorEngine_Solver_leavesLE(v___y_1219_, v___y_1217_, v___x_1224_, v___y_1221_);
return v___x_1225_;
}
}
}
v___jp_1233_:
{
if (v___y_1234_ == 0)
{
lean_dec(v_result_1232_);
lean_dec_ref(v_tree_1231_);
lean_dec(v_disjunctions_1230_);
lean_dec(v_objectives_1229_);
lean_dec(v_pinValues_1228_);
lean_dec(v_rows_1226_);
return v___y_1234_;
}
else
{
if (lean_obj_tag(v_result_1232_) == 0)
{
lean_object* v___x_1235_; uint8_t v___x_1236_; 
lean_dec(v_disjunctions_1230_);
lean_dec(v_objectives_1229_);
lean_dec(v_pinValues_1228_);
lean_dec(v_rows_1226_);
v___x_1235_ = lean_unsigned_to_nat(1000u);
v___x_1236_ = lp_TensorEngine_TensorEngine_Solver_noFeasibleLeaves(v___x_1235_, v_tree_1231_);
lean_dec_ref(v_tree_1231_);
return v___x_1236_;
}
else
{
lean_object* v_val_1237_; lean_object* v___f_1238_; uint8_t v___x_1239_; 
v_val_1237_ = lean_ctor_get(v_result_1232_, 0);
lean_inc_n(v_val_1237_, 3);
lean_dec_ref_known(v_result_1232_, 1);
v___f_1238_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_searchCheck___lam__0___boxed), 2, 1);
lean_closure_set(v___f_1238_, 0, v_val_1237_);
v___x_1239_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchCheck_spec__1(v_val_1237_, v_rows_1226_);
if (v___x_1239_ == 0)
{
lean_dec(v_disjunctions_1230_);
v___y_1217_ = v___f_1238_;
v___y_1218_ = v_pinValues_1228_;
v___y_1219_ = v_objectives_1229_;
v___y_1220_ = v_val_1237_;
v___y_1221_ = v_tree_1231_;
v___y_1222_ = v___x_1239_;
goto v___jp_1216_;
}
else
{
uint8_t v___x_1240_; 
lean_inc(v_val_1237_);
v___x_1240_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchDisjOk_spec__1___at___00TensorEngine_Solver_searchCheck_spec__2(v_val_1237_, v_disjunctions_1230_);
v___y_1217_ = v___f_1238_;
v___y_1218_ = v_pinValues_1228_;
v___y_1219_ = v_objectives_1229_;
v___y_1220_ = v_val_1237_;
v___y_1221_ = v_tree_1231_;
v___y_1222_ = v___x_1240_;
goto v___jp_1216_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_searchCheck___boxed(lean_object* v_s_1249_){
_start:
{
uint8_t v_res_1250_; lean_object* v_r_1251_; 
v_res_1250_ = lp_TensorEngine_TensorEngine_Solver_searchCheck(v_s_1249_);
v_r_1251_ = lean_box(v_res_1250_);
return v_r_1251_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dotQ(lean_object* v_p_1255_, lean_object* v_w_1256_){
_start:
{
lean_object* v___f_1257_; lean_object* v___x_1258_; lean_object* v___x_1259_; lean_object* v___x_1260_; 
v___f_1257_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_dotQ___closed__0));
v___x_1258_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_dotQ___closed__1));
v___x_1259_ = l___private_Init_Data_List_Impl_0__List_zipWithTR_go___redArg(v___f_1257_, v_p_1255_, v_w_1256_, v___x_1258_);
v___x_1260_ = lp_TensorEngine_List_sum___at___00TensorEngine_Solver_eval_spec__1(v___x_1259_);
return v___x_1260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_envValue_spec__0(lean_object* v_w_1261_, lean_object* v_a_1262_, lean_object* v_a_1263_){
_start:
{
if (lean_obj_tag(v_a_1262_) == 0)
{
lean_object* v___x_1264_; 
lean_dec(v_w_1261_);
v___x_1264_ = l_List_reverse___redArg(v_a_1263_);
return v___x_1264_;
}
else
{
lean_object* v_head_1265_; lean_object* v_tail_1266_; lean_object* v___x_1268_; uint8_t v_isShared_1269_; uint8_t v_isSharedCheck_1275_; 
v_head_1265_ = lean_ctor_get(v_a_1262_, 0);
v_tail_1266_ = lean_ctor_get(v_a_1262_, 1);
v_isSharedCheck_1275_ = !lean_is_exclusive(v_a_1262_);
if (v_isSharedCheck_1275_ == 0)
{
v___x_1268_ = v_a_1262_;
v_isShared_1269_ = v_isSharedCheck_1275_;
goto v_resetjp_1267_;
}
else
{
lean_inc(v_tail_1266_);
lean_inc(v_head_1265_);
lean_dec(v_a_1262_);
v___x_1268_ = lean_box(0);
v_isShared_1269_ = v_isSharedCheck_1275_;
goto v_resetjp_1267_;
}
v_resetjp_1267_:
{
lean_object* v___x_1270_; lean_object* v___x_1272_; 
lean_inc(v_w_1261_);
v___x_1270_ = lp_TensorEngine_TensorEngine_Solver_dotQ(v_head_1265_, v_w_1261_);
if (v_isShared_1269_ == 0)
{
lean_ctor_set(v___x_1268_, 1, v_a_1263_);
lean_ctor_set(v___x_1268_, 0, v___x_1270_);
v___x_1272_ = v___x_1268_;
goto v_reusejp_1271_;
}
else
{
lean_object* v_reuseFailAlloc_1274_; 
v_reuseFailAlloc_1274_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1274_, 0, v___x_1270_);
lean_ctor_set(v_reuseFailAlloc_1274_, 1, v_a_1263_);
v___x_1272_ = v_reuseFailAlloc_1274_;
goto v_reusejp_1271_;
}
v_reusejp_1271_:
{
v_a_1262_ = v_tail_1266_;
v_a_1263_ = v___x_1272_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1(uint8_t v___y_1276_, lean_object* v_x_1277_, lean_object* v_x_1278_){
_start:
{
if (lean_obj_tag(v_x_1278_) == 0)
{
return v_x_1277_;
}
else
{
if (v___y_1276_ == 0)
{
lean_object* v_head_1279_; lean_object* v_tail_1280_; uint8_t v___x_1281_; 
v_head_1279_ = lean_ctor_get(v_x_1278_, 0);
lean_inc_n(v_head_1279_, 2);
v_tail_1280_ = lean_ctor_get(v_x_1278_, 1);
lean_inc(v_tail_1280_);
lean_dec_ref_known(v_x_1278_, 2);
lean_inc_ref(v_x_1277_);
v___x_1281_ = l_Rat_instDecidableLe(v_x_1277_, v_head_1279_);
if (v___x_1281_ == 0)
{
lean_dec(v_head_1279_);
v_x_1278_ = v_tail_1280_;
goto _start;
}
else
{
lean_dec_ref(v_x_1277_);
v_x_1277_ = v_head_1279_;
v_x_1278_ = v_tail_1280_;
goto _start;
}
}
else
{
lean_object* v_head_1284_; lean_object* v_tail_1285_; uint8_t v___x_1286_; 
v_head_1284_ = lean_ctor_get(v_x_1278_, 0);
lean_inc_n(v_head_1284_, 2);
v_tail_1285_ = lean_ctor_get(v_x_1278_, 1);
lean_inc(v_tail_1285_);
lean_dec_ref_known(v_x_1278_, 2);
lean_inc_ref(v_x_1277_);
v___x_1286_ = l_Rat_instDecidableLe(v_x_1277_, v_head_1284_);
if (v___x_1286_ == 0)
{
lean_dec_ref(v_x_1277_);
v_x_1277_ = v_head_1284_;
v_x_1278_ = v_tail_1285_;
goto _start;
}
else
{
lean_dec(v_head_1284_);
v_x_1278_ = v_tail_1285_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1___boxed(lean_object* v___y_1289_, lean_object* v_x_1290_, lean_object* v_x_1291_){
_start:
{
uint8_t v___y_173__boxed_1292_; lean_object* v_res_1293_; 
v___y_173__boxed_1292_ = lean_unbox(v___y_1289_);
v_res_1293_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1(v___y_173__boxed_1292_, v_x_1290_, v_x_1291_);
return v_res_1293_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_envValue(lean_object* v_e_1294_, lean_object* v_w_1295_){
_start:
{
uint8_t v_isMin_1296_; lean_object* v_pieces_1297_; lean_object* v___x_1298_; lean_object* v___x_1299_; 
v_isMin_1296_ = lean_ctor_get_uint8(v_e_1294_, sizeof(void*)*2);
v_pieces_1297_ = lean_ctor_get(v_e_1294_, 0);
lean_inc(v_pieces_1297_);
lean_dec_ref(v_e_1294_);
v___x_1298_ = lean_box(0);
v___x_1299_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_envValue_spec__0(v_w_1295_, v_pieces_1297_, v___x_1298_);
if (lean_obj_tag(v___x_1299_) == 0)
{
lean_object* v___x_1300_; 
v___x_1300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
return v___x_1300_;
}
else
{
lean_object* v_head_1301_; lean_object* v_tail_1302_; lean_object* v___x_1303_; 
v_head_1301_ = lean_ctor_get(v___x_1299_, 0);
lean_inc(v_head_1301_);
v_tail_1302_ = lean_ctor_get(v___x_1299_, 1);
lean_inc(v_tail_1302_);
lean_dec_ref_known(v___x_1299_, 2);
v___x_1303_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Solver_envValue_spec__1(v_isMin_1296_, v_head_1301_, v_tail_1302_);
return v___x_1303_;
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0(lean_object* v_cs_1304_, lean_object* v_e_1305_, lean_object* v_x_1306_){
_start:
{
if (lean_obj_tag(v_x_1306_) == 0)
{
uint8_t v___x_1307_; 
lean_dec_ref(v_e_1305_);
v___x_1307_ = 1;
return v___x_1307_;
}
else
{
lean_object* v_head_1308_; lean_object* v_tail_1309_; uint8_t v___y_1311_; lean_object* v_fst_1313_; lean_object* v_snd_1314_; lean_object* v___x_1315_; 
v_head_1308_ = lean_ctor_get(v_x_1306_, 0);
lean_inc(v_head_1308_);
v_tail_1309_ = lean_ctor_get(v_x_1306_, 1);
lean_inc(v_tail_1309_);
lean_dec_ref_known(v_x_1306_, 2);
v_fst_1313_ = lean_ctor_get(v_head_1308_, 0);
lean_inc(v_fst_1313_);
v_snd_1314_ = lean_ctor_get(v_head_1308_, 1);
lean_inc(v_snd_1314_);
lean_dec(v_head_1308_);
v___x_1315_ = l_List_get_x3fInternal___redArg(v_cs_1304_, v_fst_1313_);
if (lean_obj_tag(v___x_1315_) == 0)
{
uint8_t v___x_1316_; 
lean_dec(v_snd_1314_);
lean_dec(v_tail_1309_);
lean_dec_ref(v_e_1305_);
v___x_1316_ = 0;
return v___x_1316_;
}
else
{
lean_object* v_val_1317_; lean_object* v_fst_1318_; lean_object* v_snd_1319_; lean_object* v___x_1320_; uint8_t v___x_1321_; 
v_val_1317_ = lean_ctor_get(v___x_1315_, 0);
lean_inc_n(v_val_1317_, 2);
lean_dec_ref_known(v___x_1315_, 1);
v_fst_1318_ = lean_ctor_get(v_snd_1314_, 0);
lean_inc(v_fst_1318_);
v_snd_1319_ = lean_ctor_get(v_snd_1314_, 1);
lean_inc(v_snd_1319_);
lean_dec(v_snd_1314_);
v___x_1320_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_val_1317_);
v___x_1321_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_fst_1318_, v___x_1320_);
lean_dec(v___x_1320_);
if (v___x_1321_ == 0)
{
lean_dec(v_snd_1319_);
lean_dec(v_fst_1318_);
lean_dec(v_val_1317_);
v___y_1311_ = v___x_1321_;
goto v___jp_1310_;
}
else
{
lean_object* v___x_1322_; lean_object* v___x_1323_; uint8_t v___x_1324_; 
lean_inc_ref(v_e_1305_);
v___x_1322_ = lp_TensorEngine_TensorEngine_Solver_envValue(v_e_1305_, v_snd_1319_);
v___x_1323_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_val_1317_, v_fst_1318_);
lean_dec(v_val_1317_);
v___x_1324_ = l_instDecidableEqRat_decEq(v___x_1322_, v___x_1323_);
lean_dec_ref(v___x_1323_);
lean_dec_ref(v___x_1322_);
v___y_1311_ = v___x_1324_;
goto v___jp_1310_;
}
}
v___jp_1310_:
{
if (v___y_1311_ == 0)
{
lean_dec(v_tail_1309_);
lean_dec_ref(v_e_1305_);
return v___y_1311_;
}
else
{
v_x_1306_ = v_tail_1309_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0___boxed(lean_object* v_cs_1325_, lean_object* v_e_1326_, lean_object* v_x_1327_){
_start:
{
uint8_t v_res_1328_; lean_object* v_r_1329_; 
v_res_1328_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0(v_cs_1325_, v_e_1326_, v_x_1327_);
lean_dec(v_cs_1325_);
v_r_1329_ = lean_box(v_res_1328_);
return v_r_1329_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_envelopeOk(lean_object* v_cs_1330_, lean_object* v_e_1331_){
_start:
{
lean_object* v_samples_1332_; uint8_t v___x_1333_; 
v_samples_1332_ = lean_ctor_get(v_e_1331_, 1);
lean_inc(v_samples_1332_);
v___x_1333_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_envelopeOk_spec__0(v_cs_1330_, v_e_1331_, v_samples_1332_);
return v___x_1333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_envelopeOk___boxed(lean_object* v_cs_1334_, lean_object* v_e_1335_){
_start:
{
uint8_t v_res_1336_; lean_object* v_r_1337_; 
v_res_1336_ = lp_TensorEngine_TensorEngine_Solver_envelopeOk(v_cs_1334_, v_e_1335_);
lean_dec(v_cs_1334_);
v_r_1337_ = lean_box(v_res_1336_);
return v_r_1337_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pointAt(lean_object* v_p_1338_, lean_object* v_i_1339_){
_start:
{
lean_object* v___x_1340_; lean_object* v___x_1341_; 
v___x_1340_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1341_ = l_List_getD___redArg(v_p_1338_, v_i_1339_, v___x_1340_);
return v___x_1341_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pointAt___boxed(lean_object* v_p_1342_, lean_object* v_i_1343_){
_start:
{
lean_object* v_res_1344_; 
v_res_1344_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_p_1342_, v_i_1343_);
lean_dec(v_p_1342_);
return v_res_1344_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_boundOk_spec__0(lean_object* v_a_1345_, lean_object* v_a_1346_){
_start:
{
if (lean_obj_tag(v_a_1345_) == 0)
{
lean_object* v___x_1347_; 
v___x_1347_ = l_List_reverse___redArg(v_a_1346_);
return v___x_1347_;
}
else
{
lean_object* v_head_1348_; lean_object* v_tail_1349_; lean_object* v___x_1351_; uint8_t v_isShared_1352_; uint8_t v_isSharedCheck_1367_; 
v_head_1348_ = lean_ctor_get(v_a_1345_, 0);
v_tail_1349_ = lean_ctor_get(v_a_1345_, 1);
v_isSharedCheck_1367_ = !lean_is_exclusive(v_a_1345_);
if (v_isSharedCheck_1367_ == 0)
{
v___x_1351_ = v_a_1345_;
v_isShared_1352_ = v_isSharedCheck_1367_;
goto v_resetjp_1350_;
}
else
{
lean_inc(v_tail_1349_);
lean_inc(v_head_1348_);
lean_dec(v_a_1345_);
v___x_1351_ = lean_box(0);
v_isShared_1352_ = v_isSharedCheck_1367_;
goto v_resetjp_1350_;
}
v_resetjp_1350_:
{
lean_object* v_fst_1353_; lean_object* v_snd_1354_; lean_object* v___x_1356_; uint8_t v_isShared_1357_; uint8_t v_isSharedCheck_1366_; 
v_fst_1353_ = lean_ctor_get(v_head_1348_, 0);
v_snd_1354_ = lean_ctor_get(v_head_1348_, 1);
v_isSharedCheck_1366_ = !lean_is_exclusive(v_head_1348_);
if (v_isSharedCheck_1366_ == 0)
{
v___x_1356_ = v_head_1348_;
v_isShared_1357_ = v_isSharedCheck_1366_;
goto v_resetjp_1355_;
}
else
{
lean_inc(v_snd_1354_);
lean_inc(v_fst_1353_);
lean_dec(v_head_1348_);
v___x_1356_ = lean_box(0);
v_isShared_1357_ = v_isSharedCheck_1366_;
goto v_resetjp_1355_;
}
v_resetjp_1355_:
{
lean_object* v___x_1358_; lean_object* v___x_1360_; 
v___x_1358_ = l_Rat_neg(v_snd_1354_);
if (v_isShared_1357_ == 0)
{
lean_ctor_set(v___x_1356_, 1, v___x_1358_);
v___x_1360_ = v___x_1356_;
goto v_reusejp_1359_;
}
else
{
lean_object* v_reuseFailAlloc_1365_; 
v_reuseFailAlloc_1365_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1365_, 0, v_fst_1353_);
lean_ctor_set(v_reuseFailAlloc_1365_, 1, v___x_1358_);
v___x_1360_ = v_reuseFailAlloc_1365_;
goto v_reusejp_1359_;
}
v_reusejp_1359_:
{
lean_object* v___x_1362_; 
if (v_isShared_1352_ == 0)
{
lean_ctor_set(v___x_1351_, 1, v_a_1346_);
lean_ctor_set(v___x_1351_, 0, v___x_1360_);
v___x_1362_ = v___x_1351_;
goto v_reusejp_1361_;
}
else
{
lean_object* v_reuseFailAlloc_1364_; 
v_reuseFailAlloc_1364_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1364_, 0, v___x_1360_);
lean_ctor_set(v_reuseFailAlloc_1364_, 1, v_a_1346_);
v___x_1362_ = v_reuseFailAlloc_1364_;
goto v_reusejp_1361_;
}
v_reusejp_1361_:
{
v_a_1345_ = v_tail_1349_;
v_a_1346_ = v___x_1362_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_boundOk(lean_object* v_rows_1368_, lean_object* v_fixed_1369_, lean_object* v_x_1370_, lean_object* v_b_1371_){
_start:
{
lean_object* v_form_1372_; lean_object* v_dual_1373_; lean_object* v___x_1374_; lean_object* v___x_1375_; lean_object* v___x_1376_; lean_object* v___x_1377_; lean_object* v_f_1378_; uint8_t v___y_1380_; uint8_t v___x_1386_; 
v_form_1372_ = lean_ctor_get(v_b_1371_, 0);
lean_inc_n(v_form_1372_, 2);
v_dual_1373_ = lean_ctor_get(v_b_1371_, 1);
lean_inc_n(v_dual_1373_, 3);
lean_dec_ref(v_b_1371_);
v___x_1374_ = lp_TensorEngine_TensorEngine_Solver_combine(v_rows_1368_, v_dual_1373_);
v___x_1375_ = lean_box(0);
v___x_1376_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_boundOk_spec__0(v_form_1372_, v___x_1375_);
v___x_1377_ = l_List_appendTR___redArg(v___x_1374_, v___x_1376_);
v_f_1378_ = lp_TensorEngine_TensorEngine_Solver_normalize(v___x_1377_);
v___x_1386_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_dual_1373_);
if (v___x_1386_ == 0)
{
v___y_1380_ = v___x_1386_;
goto v___jp_1379_;
}
else
{
uint8_t v___x_1387_; 
v___x_1387_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(v_fixed_1369_, v_f_1378_);
v___y_1380_ = v___x_1387_;
goto v___jp_1379_;
}
v___jp_1379_:
{
if (v___y_1380_ == 0)
{
lean_dec(v_f_1378_);
lean_dec(v_dual_1373_);
lean_dec(v_form_1372_);
lean_dec_ref(v_x_1370_);
return v___y_1380_;
}
else
{
lean_object* v___x_1381_; lean_object* v___x_1382_; lean_object* v___x_1383_; lean_object* v___x_1384_; uint8_t v___x_1385_; 
v___x_1381_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v_rows_1368_, v_dual_1373_);
lean_inc_ref(v_x_1370_);
v___x_1382_ = lp_TensorEngine_TensorEngine_Solver_eval(v_f_1378_, v_x_1370_);
v___x_1383_ = l_Rat_sub(v___x_1381_, v___x_1382_);
v___x_1384_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1372_, v_x_1370_);
v___x_1385_ = l_Rat_instDecidableLe(v___x_1383_, v___x_1384_);
return v___x_1385_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_boundOk___boxed(lean_object* v_rows_1388_, lean_object* v_fixed_1389_, lean_object* v_x_1390_, lean_object* v_b_1391_){
_start:
{
uint8_t v_res_1392_; lean_object* v_r_1393_; 
v_res_1392_ = lp_TensorEngine_TensorEngine_Solver_boundOk(v_rows_1388_, v_fixed_1389_, v_x_1390_, v_b_1391_);
lean_dec(v_fixed_1389_);
lean_dec(v_rows_1388_);
v_r_1393_ = lean_box(v_res_1392_);
return v_r_1393_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_holdsAt(lean_object* v_r_1394_, lean_object* v_x_1395_){
_start:
{
lean_object* v_form_1396_; lean_object* v_bound_1397_; lean_object* v___x_1398_; uint8_t v___x_1399_; 
v_form_1396_ = lean_ctor_get(v_r_1394_, 0);
lean_inc(v_form_1396_);
v_bound_1397_ = lean_ctor_get(v_r_1394_, 1);
lean_inc_ref(v_bound_1397_);
lean_dec_ref(v_r_1394_);
v___x_1398_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1396_, v_x_1395_);
v___x_1399_ = l_Rat_instDecidableLe(v___x_1398_, v_bound_1397_);
return v___x_1399_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_holdsAt___boxed(lean_object* v_r_1400_, lean_object* v_x_1401_){
_start:
{
uint8_t v_res_1402_; lean_object* v_r_1403_; 
v_res_1402_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_r_1400_, v_x_1401_);
v_r_1403_ = lean_box(v_res_1402_);
return v_r_1403_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0(lean_object* v_x_1404_, lean_object* v_x_1405_){
_start:
{
if (lean_obj_tag(v_x_1405_) == 0)
{
uint8_t v___x_1406_; 
lean_dec_ref(v_x_1404_);
v___x_1406_ = 0;
return v___x_1406_;
}
else
{
lean_object* v_head_1407_; lean_object* v_tail_1408_; uint8_t v___x_1409_; 
v_head_1407_ = lean_ctor_get(v_x_1405_, 0);
lean_inc(v_head_1407_);
v_tail_1408_ = lean_ctor_get(v_x_1405_, 1);
lean_inc(v_tail_1408_);
lean_dec_ref_known(v_x_1405_, 2);
lean_inc_ref(v_x_1404_);
v___x_1409_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_1407_, v_x_1404_);
if (v___x_1409_ == 0)
{
v_x_1405_ = v_tail_1408_;
goto _start;
}
else
{
lean_dec(v_tail_1408_);
lean_dec_ref(v_x_1404_);
return v___x_1409_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___boxed(lean_object* v_x_1411_, lean_object* v_x_1412_){
_start:
{
uint8_t v_res_1413_; lean_object* v_r_1414_; 
v_res_1413_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0(v_x_1411_, v_x_1412_);
v_r_1414_ = lean_box(v_res_1413_);
return v_r_1414_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1(lean_object* v_x_1415_, lean_object* v_x_1416_){
_start:
{
if (lean_obj_tag(v_x_1416_) == 0)
{
uint8_t v___x_1417_; 
lean_dec_ref(v_x_1415_);
v___x_1417_ = 1;
return v___x_1417_;
}
else
{
lean_object* v_head_1418_; lean_object* v_tail_1419_; uint8_t v___x_1420_; 
v_head_1418_ = lean_ctor_get(v_x_1416_, 0);
lean_inc(v_head_1418_);
v_tail_1419_ = lean_ctor_get(v_x_1416_, 1);
lean_inc(v_tail_1419_);
lean_dec_ref_known(v_x_1416_, 2);
lean_inc_ref(v_x_1415_);
v___x_1420_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0(v_x_1415_, v_head_1418_);
if (v___x_1420_ == 0)
{
lean_dec(v_tail_1419_);
lean_dec_ref(v_x_1415_);
return v___x_1420_;
}
else
{
v_x_1416_ = v_tail_1419_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___boxed(lean_object* v_x_1422_, lean_object* v_x_1423_){
_start:
{
uint8_t v_res_1424_; lean_object* v_r_1425_; 
v_res_1424_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1(v_x_1422_, v_x_1423_);
v_r_1425_ = lean_box(v_res_1424_);
return v_r_1425_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_disjOk(lean_object* v_ds_1426_, lean_object* v_x_1427_){
_start:
{
uint8_t v___x_1428_; 
v___x_1428_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1(v_x_1427_, v_ds_1426_);
return v___x_1428_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_disjOk___boxed(lean_object* v_ds_1429_, lean_object* v_x_1430_){
_start:
{
uint8_t v_res_1431_; lean_object* v_r_1432_; 
v_res_1431_ = lp_TensorEngine_TensorEngine_Solver_disjOk(v_ds_1429_, v_x_1430_);
v_r_1432_ = lean_box(v_res_1431_);
return v_r_1432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorIdx(lean_object* v_x_1433_){
_start:
{
switch(lean_obj_tag(v_x_1433_))
{
case 0:
{
lean_object* v___x_1434_; 
v___x_1434_ = lean_unsigned_to_nat(0u);
return v___x_1434_;
}
case 1:
{
lean_object* v___x_1435_; 
v___x_1435_ = lean_unsigned_to_nat(1u);
return v___x_1435_;
}
default: 
{
lean_object* v___x_1436_; 
v___x_1436_ = lean_unsigned_to_nat(2u);
return v___x_1436_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorIdx___boxed(lean_object* v_x_1437_){
_start:
{
lean_object* v_res_1438_; 
v_res_1438_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorIdx(v_x_1437_);
lean_dec_ref(v_x_1437_);
return v_res_1438_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(lean_object* v_t_1439_, lean_object* v_k_1440_){
_start:
{
if (lean_obj_tag(v_t_1439_) == 2)
{
lean_object* v_disj_1441_; lean_object* v_children_1442_; lean_object* v___x_1443_; 
v_disj_1441_ = lean_ctor_get(v_t_1439_, 0);
lean_inc(v_disj_1441_);
v_children_1442_ = lean_ctor_get(v_t_1439_, 1);
lean_inc(v_children_1442_);
lean_dec_ref_known(v_t_1439_, 2);
v___x_1443_ = lean_apply_2(v_k_1440_, v_disj_1441_, v_children_1442_);
return v___x_1443_;
}
else
{
lean_object* v_dual_1444_; lean_object* v___x_1445_; 
v_dual_1444_ = lean_ctor_get(v_t_1439_, 0);
lean_inc(v_dual_1444_);
lean_dec_ref(v_t_1439_);
v___x_1445_ = lean_apply_1(v_k_1440_, v_dual_1444_);
return v___x_1445_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim(lean_object* v_motive__1_1446_, lean_object* v_ctorIdx_1447_, lean_object* v_t_1448_, lean_object* v_h_1449_, lean_object* v_k_1450_){
_start:
{
lean_object* v___x_1451_; 
v___x_1451_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1448_, v_k_1450_);
return v___x_1451_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___boxed(lean_object* v_motive__1_1452_, lean_object* v_ctorIdx_1453_, lean_object* v_t_1454_, lean_object* v_h_1455_, lean_object* v_k_1456_){
_start:
{
lean_object* v_res_1457_; 
v_res_1457_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim(v_motive__1_1452_, v_ctorIdx_1453_, v_t_1454_, v_h_1455_, v_k_1456_);
lean_dec(v_ctorIdx_1453_);
return v_res_1457_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_leaf_elim___redArg(lean_object* v_t_1458_, lean_object* v_leaf_1459_){
_start:
{
lean_object* v___x_1460_; 
v___x_1460_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1458_, v_leaf_1459_);
return v___x_1460_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_leaf_elim(lean_object* v_motive__1_1461_, lean_object* v_t_1462_, lean_object* v_h_1463_, lean_object* v_leaf_1464_){
_start:
{
lean_object* v___x_1465_; 
v___x_1465_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1462_, v_leaf_1464_);
return v___x_1465_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_empty_elim___redArg(lean_object* v_t_1466_, lean_object* v_empty_1467_){
_start:
{
lean_object* v___x_1468_; 
v___x_1468_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1466_, v_empty_1467_);
return v___x_1468_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_empty_elim(lean_object* v_motive__1_1469_, lean_object* v_t_1470_, lean_object* v_h_1471_, lean_object* v_empty_1472_){
_start:
{
lean_object* v___x_1473_; 
v___x_1473_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1470_, v_empty_1472_);
return v___x_1473_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_split_elim___redArg(lean_object* v_t_1474_, lean_object* v_split_1475_){
_start:
{
lean_object* v___x_1476_; 
v___x_1476_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1474_, v_split_1475_);
return v___x_1476_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Proof_split_elim(lean_object* v_motive__1_1477_, lean_object* v_t_1478_, lean_object* v_h_1479_, lean_object* v_split_1480_){
_start:
{
lean_object* v___x_1481_; 
v___x_1481_ = lp_TensorEngine_TensorEngine_Solver_Proof_ctorElim___redArg(v_t_1478_, v_split_1480_);
return v___x_1481_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_emptyOk(lean_object* v_rows_1482_, lean_object* v_fixed_1483_, lean_object* v_x_1484_, lean_object* v_dual_1485_){
_start:
{
lean_object* v___x_1486_; lean_object* v_f_1487_; uint8_t v___y_1489_; uint8_t v___x_1495_; 
lean_inc_n(v_dual_1485_, 2);
v___x_1486_ = lp_TensorEngine_TensorEngine_Solver_combine(v_rows_1482_, v_dual_1485_);
v_f_1487_ = lp_TensorEngine_TensorEngine_Solver_normalize(v___x_1486_);
v___x_1495_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__0(v_dual_1485_);
if (v___x_1495_ == 0)
{
v___y_1489_ = v___x_1495_;
goto v___jp_1488_;
}
else
{
uint8_t v___x_1496_; 
v___x_1496_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_stepOk_spec__1(v_fixed_1483_, v_f_1487_);
v___y_1489_ = v___x_1496_;
goto v___jp_1488_;
}
v___jp_1488_:
{
if (v___y_1489_ == 0)
{
lean_dec(v_f_1487_);
lean_dec(v_dual_1485_);
lean_dec_ref(v_x_1484_);
return v___y_1489_;
}
else
{
lean_object* v___x_1490_; lean_object* v___x_1491_; lean_object* v___x_1492_; lean_object* v___x_1493_; uint8_t v___x_1494_; 
v___x_1490_ = lp_TensorEngine_TensorEngine_Solver_dualBound(v_rows_1482_, v_dual_1485_);
v___x_1491_ = lp_TensorEngine_TensorEngine_Solver_eval(v_f_1487_, v_x_1484_);
v___x_1492_ = l_Rat_sub(v___x_1490_, v___x_1491_);
v___x_1493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1494_ = l_Rat_blt(v___x_1492_, v___x_1493_);
return v___x_1494_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_emptyOk___boxed(lean_object* v_rows_1497_, lean_object* v_fixed_1498_, lean_object* v_x_1499_, lean_object* v_dual_1500_){
_start:
{
uint8_t v_res_1501_; lean_object* v_r_1502_; 
v_res_1501_ = lp_TensorEngine_TensorEngine_Solver_emptyOk(v_rows_1497_, v_fixed_1498_, v_x_1499_, v_dual_1500_);
lean_dec(v_fixed_1498_);
lean_dec(v_rows_1497_);
v_r_1502_ = lean_box(v_res_1501_);
return v_r_1502_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_proofOk(lean_object* v_ds_1503_, lean_object* v_x_1504_, lean_object* v_fixed_1505_, lean_object* v_form_1506_, lean_object* v_x_1507_, lean_object* v_x_1508_, lean_object* v_x_1509_){
_start:
{
lean_object* v_zero_1510_; uint8_t v_isZero_1511_; 
v_zero_1510_ = lean_unsigned_to_nat(0u);
v_isZero_1511_ = lean_nat_dec_eq(v_x_1507_, v_zero_1510_);
if (v_isZero_1511_ == 1)
{
uint8_t v___x_1512_; 
lean_dec_ref(v_x_1509_);
lean_dec(v_x_1508_);
lean_dec(v_form_1506_);
lean_dec_ref(v_x_1504_);
v___x_1512_ = 0;
return v___x_1512_;
}
else
{
switch(lean_obj_tag(v_x_1509_))
{
case 0:
{
lean_object* v_dual_1513_; lean_object* v___x_1514_; uint8_t v___x_1515_; 
v_dual_1513_ = lean_ctor_get(v_x_1509_, 0);
lean_inc(v_dual_1513_);
lean_dec_ref_known(v_x_1509_, 1);
v___x_1514_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1514_, 0, v_form_1506_);
lean_ctor_set(v___x_1514_, 1, v_dual_1513_);
v___x_1515_ = lp_TensorEngine_TensorEngine_Solver_boundOk(v_x_1508_, v_fixed_1505_, v_x_1504_, v___x_1514_);
lean_dec(v_x_1508_);
return v___x_1515_;
}
case 1:
{
lean_object* v_dual_1516_; uint8_t v___x_1517_; 
lean_dec(v_form_1506_);
v_dual_1516_ = lean_ctor_get(v_x_1509_, 0);
lean_inc(v_dual_1516_);
lean_dec_ref_known(v_x_1509_, 1);
v___x_1517_ = lp_TensorEngine_TensorEngine_Solver_emptyOk(v_x_1508_, v_fixed_1505_, v_x_1504_, v_dual_1516_);
lean_dec(v_x_1508_);
return v___x_1517_;
}
default: 
{
lean_object* v_disj_1518_; lean_object* v_children_1519_; lean_object* v___x_1520_; 
v_disj_1518_ = lean_ctor_get(v_x_1509_, 0);
lean_inc(v_disj_1518_);
v_children_1519_ = lean_ctor_get(v_x_1509_, 1);
lean_inc(v_children_1519_);
lean_dec_ref_known(v_x_1509_, 2);
v___x_1520_ = l_List_get_x3fInternal___redArg(v_ds_1503_, v_disj_1518_);
if (lean_obj_tag(v___x_1520_) == 0)
{
lean_dec(v_children_1519_);
lean_dec(v_x_1508_);
lean_dec(v_form_1506_);
lean_dec_ref(v_x_1504_);
return v_isZero_1511_;
}
else
{
lean_object* v_val_1521_; lean_object* v___x_1522_; lean_object* v___x_1523_; uint8_t v___x_1524_; 
v_val_1521_ = lean_ctor_get(v___x_1520_, 0);
lean_inc(v_val_1521_);
lean_dec_ref_known(v___x_1520_, 1);
v___x_1522_ = l_List_lengthTR___redArg(v_children_1519_);
v___x_1523_ = l_List_lengthTR___redArg(v_val_1521_);
v___x_1524_ = lean_nat_dec_eq(v___x_1522_, v___x_1523_);
lean_dec(v___x_1522_);
if (v___x_1524_ == 0)
{
lean_dec(v___x_1523_);
lean_dec(v_val_1521_);
lean_dec(v_children_1519_);
lean_dec(v_x_1508_);
lean_dec(v_form_1506_);
lean_dec_ref(v_x_1504_);
return v___x_1524_;
}
else
{
lean_object* v_one_1525_; lean_object* v_n_1526_; lean_object* v___x_1527_; uint8_t v___x_1528_; 
v_one_1525_ = lean_unsigned_to_nat(1u);
v_n_1526_ = lean_nat_sub(v_x_1507_, v_one_1525_);
v___x_1527_ = l_List_range(v___x_1523_);
v___x_1528_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0(v_val_1521_, v_children_1519_, v_x_1508_, v_ds_1503_, v_x_1504_, v_fixed_1505_, v_form_1506_, v_n_1526_, v___x_1527_);
lean_dec(v_n_1526_);
lean_dec(v_children_1519_);
lean_dec(v_val_1521_);
return v___x_1528_;
}
}
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0(lean_object* v_val_1529_, lean_object* v_children_1530_, lean_object* v_x_1531_, lean_object* v_ds_1532_, lean_object* v_x_1533_, lean_object* v_fixed_1534_, lean_object* v_form_1535_, lean_object* v_n_1536_, lean_object* v_x_1537_){
_start:
{
if (lean_obj_tag(v_x_1537_) == 0)
{
uint8_t v___x_1538_; 
lean_dec(v_form_1535_);
lean_dec_ref(v_x_1533_);
lean_dec(v_x_1531_);
v___x_1538_ = 1;
return v___x_1538_;
}
else
{
lean_object* v_head_1539_; lean_object* v_tail_1540_; lean_object* v___x_1542_; uint8_t v_isShared_1543_; uint8_t v_isSharedCheck_1557_; 
v_head_1539_ = lean_ctor_get(v_x_1537_, 0);
v_tail_1540_ = lean_ctor_get(v_x_1537_, 1);
v_isSharedCheck_1557_ = !lean_is_exclusive(v_x_1537_);
if (v_isSharedCheck_1557_ == 0)
{
v___x_1542_ = v_x_1537_;
v_isShared_1543_ = v_isSharedCheck_1557_;
goto v_resetjp_1541_;
}
else
{
lean_inc(v_tail_1540_);
lean_inc(v_head_1539_);
lean_dec(v_x_1537_);
v___x_1542_ = lean_box(0);
v_isShared_1543_ = v_isSharedCheck_1557_;
goto v_resetjp_1541_;
}
v_resetjp_1541_:
{
lean_object* v___x_1544_; 
lean_inc(v_head_1539_);
v___x_1544_ = l_List_get_x3fInternal___redArg(v_val_1529_, v_head_1539_);
if (lean_obj_tag(v___x_1544_) == 1)
{
lean_object* v_val_1545_; lean_object* v___x_1546_; 
v_val_1545_ = lean_ctor_get(v___x_1544_, 0);
lean_inc(v_val_1545_);
lean_dec_ref_known(v___x_1544_, 1);
v___x_1546_ = l_List_get_x3fInternal___redArg(v_children_1530_, v_head_1539_);
if (lean_obj_tag(v___x_1546_) == 1)
{
lean_object* v_val_1547_; lean_object* v___x_1548_; lean_object* v___x_1550_; 
v_val_1547_ = lean_ctor_get(v___x_1546_, 0);
lean_inc(v_val_1547_);
lean_dec_ref_known(v___x_1546_, 1);
v___x_1548_ = lean_box(0);
if (v_isShared_1543_ == 0)
{
lean_ctor_set(v___x_1542_, 1, v___x_1548_);
lean_ctor_set(v___x_1542_, 0, v_val_1545_);
v___x_1550_ = v___x_1542_;
goto v_reusejp_1549_;
}
else
{
lean_object* v_reuseFailAlloc_1554_; 
v_reuseFailAlloc_1554_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1554_, 0, v_val_1545_);
lean_ctor_set(v_reuseFailAlloc_1554_, 1, v___x_1548_);
v___x_1550_ = v_reuseFailAlloc_1554_;
goto v_reusejp_1549_;
}
v_reusejp_1549_:
{
lean_object* v___x_1551_; uint8_t v___x_1552_; 
lean_inc(v_x_1531_);
v___x_1551_ = l_List_appendTR___redArg(v_x_1531_, v___x_1550_);
lean_inc(v_form_1535_);
lean_inc_ref(v_x_1533_);
v___x_1552_ = lp_TensorEngine_TensorEngine_Solver_proofOk(v_ds_1532_, v_x_1533_, v_fixed_1534_, v_form_1535_, v_n_1536_, v___x_1551_, v_val_1547_);
if (v___x_1552_ == 0)
{
lean_dec(v_tail_1540_);
lean_dec(v_form_1535_);
lean_dec_ref(v_x_1533_);
lean_dec(v_x_1531_);
return v___x_1552_;
}
else
{
v_x_1537_ = v_tail_1540_;
goto _start;
}
}
}
else
{
uint8_t v___x_1555_; 
lean_dec(v___x_1546_);
lean_dec(v_val_1545_);
lean_del_object(v___x_1542_);
lean_dec(v_tail_1540_);
lean_dec(v_form_1535_);
lean_dec_ref(v_x_1533_);
lean_dec(v_x_1531_);
v___x_1555_ = 0;
return v___x_1555_;
}
}
else
{
uint8_t v___x_1556_; 
lean_dec(v___x_1544_);
lean_del_object(v___x_1542_);
lean_dec(v_tail_1540_);
lean_dec(v_head_1539_);
lean_dec(v_form_1535_);
lean_dec_ref(v_x_1533_);
lean_dec(v_x_1531_);
v___x_1556_ = 0;
return v___x_1556_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0___boxed(lean_object* v_val_1558_, lean_object* v_children_1559_, lean_object* v_x_1560_, lean_object* v_ds_1561_, lean_object* v_x_1562_, lean_object* v_fixed_1563_, lean_object* v_form_1564_, lean_object* v_n_1565_, lean_object* v_x_1566_){
_start:
{
uint8_t v_res_1567_; lean_object* v_r_1568_; 
v_res_1567_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_proofOk_spec__0(v_val_1558_, v_children_1559_, v_x_1560_, v_ds_1561_, v_x_1562_, v_fixed_1563_, v_form_1564_, v_n_1565_, v_x_1566_);
lean_dec(v_n_1565_);
lean_dec(v_fixed_1563_);
lean_dec(v_ds_1561_);
lean_dec(v_children_1559_);
lean_dec(v_val_1558_);
v_r_1568_ = lean_box(v_res_1567_);
return v_r_1568_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_proofOk___boxed(lean_object* v_ds_1569_, lean_object* v_x_1570_, lean_object* v_fixed_1571_, lean_object* v_form_1572_, lean_object* v_x_1573_, lean_object* v_x_1574_, lean_object* v_x_1575_){
_start:
{
uint8_t v_res_1576_; lean_object* v_r_1577_; 
v_res_1576_ = lp_TensorEngine_TensorEngine_Solver_proofOk(v_ds_1569_, v_x_1570_, v_fixed_1571_, v_form_1572_, v_x_1573_, v_x_1574_, v_x_1575_);
lean_dec(v_x_1573_);
lean_dec(v_fixed_1571_);
lean_dec(v_ds_1569_);
v_r_1577_ = lean_box(v_res_1576_);
return v_r_1577_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_bndOk(lean_object* v_u_1578_, lean_object* v_b_1579_){
_start:
{
lean_object* v_lp_1580_; lean_object* v_disjunctions_1581_; lean_object* v_rows_1582_; lean_object* v_pins_1583_; lean_object* v_form_1584_; lean_object* v_extra_1585_; lean_object* v_proof_1586_; lean_object* v___x_1587_; lean_object* v___x_1588_; lean_object* v___x_1589_; lean_object* v___x_1590_; lean_object* v___x_1591_; uint8_t v___x_1592_; 
v_lp_1580_ = lean_ctor_get(v_u_1578_, 0);
lean_inc_ref(v_lp_1580_);
v_disjunctions_1581_ = lean_ctor_get(v_u_1578_, 1);
lean_inc(v_disjunctions_1581_);
lean_dec_ref(v_u_1578_);
v_rows_1582_ = lean_ctor_get(v_lp_1580_, 1);
lean_inc(v_rows_1582_);
v_pins_1583_ = lean_ctor_get(v_lp_1580_, 3);
lean_inc(v_pins_1583_);
v_form_1584_ = lean_ctor_get(v_b_1579_, 0);
lean_inc(v_form_1584_);
v_extra_1585_ = lean_ctor_get(v_b_1579_, 1);
lean_inc(v_extra_1585_);
v_proof_1586_ = lean_ctor_get(v_b_1579_, 2);
lean_inc_ref(v_proof_1586_);
lean_dec_ref(v_b_1579_);
v___x_1587_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_1587_, 0, v_lp_1580_);
v___x_1588_ = l_List_appendTR___redArg(v_pins_1583_, v_extra_1585_);
v___x_1589_ = l_List_lengthTR___redArg(v_disjunctions_1581_);
v___x_1590_ = lean_unsigned_to_nat(2u);
v___x_1591_ = lean_nat_add(v___x_1589_, v___x_1590_);
lean_dec(v___x_1589_);
v___x_1592_ = lp_TensorEngine_TensorEngine_Solver_proofOk(v_disjunctions_1581_, v___x_1587_, v___x_1588_, v_form_1584_, v___x_1591_, v_rows_1582_, v_proof_1586_);
lean_dec(v___x_1591_);
lean_dec(v___x_1588_);
lean_dec(v_disjunctions_1581_);
return v___x_1592_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_bndOk___boxed(lean_object* v_u_1593_, lean_object* v_b_1594_){
_start:
{
uint8_t v_res_1595_; lean_object* v_r_1596_; 
v_res_1595_ = lp_TensorEngine_TensorEngine_Solver_bndOk(v_u_1593_, v_b_1594_);
v_r_1596_ = lean_box(v_res_1595_);
return v_r_1596_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3(lean_object* v_u_1597_, uint8_t v___x_1598_, lean_object* v_g_1599_, lean_object* v_x_1600_){
_start:
{
if (lean_obj_tag(v_x_1600_) == 0)
{
uint8_t v___x_1601_; 
lean_dec_ref(v_g_1599_);
lean_dec_ref(v_u_1597_);
v___x_1601_ = 1;
return v___x_1601_;
}
else
{
lean_object* v_head_1602_; lean_object* v_tail_1603_; uint8_t v___y_1605_; lean_object* v_lp_1607_; lean_object* v___x_1608_; uint8_t v___x_1609_; 
v_head_1602_ = lean_ctor_get(v_x_1600_, 0);
lean_inc_n(v_head_1602_, 2);
v_tail_1603_ = lean_ctor_get(v_x_1600_, 1);
lean_inc(v_tail_1603_);
lean_dec_ref_known(v_x_1600_, 2);
v_lp_1607_ = lean_ctor_get(v_u_1597_, 0);
lean_inc_ref(v_lp_1607_);
v___x_1608_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_1608_, 0, v_lp_1607_);
v___x_1609_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_1602_, v___x_1608_);
if (v___x_1609_ == 0)
{
lean_dec(v_head_1602_);
v___y_1605_ = v___x_1598_;
goto v___jp_1604_;
}
else
{
lean_object* v_form_1610_; lean_object* v_dir_1611_; lean_object* v___x_1612_; lean_object* v___x_1613_; lean_object* v___x_1614_; uint8_t v___x_1615_; 
v_form_1610_ = lean_ctor_get(v_head_1602_, 0);
lean_inc(v_form_1610_);
lean_dec(v_head_1602_);
v_dir_1611_ = lean_ctor_get(v_g_1599_, 1);
lean_inc(v_dir_1611_);
v___x_1612_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_pointAt___boxed), 2, 1);
lean_closure_set(v___x_1612_, 0, v_dir_1611_);
v___x_1613_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1610_, v___x_1612_);
v___x_1614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1615_ = l_Rat_instDecidableLe(v___x_1613_, v___x_1614_);
v___y_1605_ = v___x_1615_;
goto v___jp_1604_;
}
v___jp_1604_:
{
if (v___y_1605_ == 0)
{
lean_dec(v_tail_1603_);
lean_dec_ref(v_g_1599_);
lean_dec_ref(v_u_1597_);
return v___y_1605_;
}
else
{
v_x_1600_ = v_tail_1603_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3___boxed(lean_object* v_u_1616_, lean_object* v___x_1617_, lean_object* v_g_1618_, lean_object* v_x_1619_){
_start:
{
uint8_t v___x_833__boxed_1620_; uint8_t v_res_1621_; lean_object* v_r_1622_; 
v___x_833__boxed_1620_ = lean_unbox(v___x_1617_);
v_res_1621_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3(v_u_1616_, v___x_833__boxed_1620_, v_g_1618_, v_x_1619_);
v_r_1622_ = lean_box(v_res_1621_);
return v_r_1622_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4(lean_object* v_u_1623_, uint8_t v___x_1624_, lean_object* v_g_1625_, lean_object* v_x_1626_){
_start:
{
if (lean_obj_tag(v_x_1626_) == 0)
{
uint8_t v___x_1627_; 
lean_dec_ref(v_g_1625_);
lean_dec_ref(v_u_1623_);
v___x_1627_ = 1;
return v___x_1627_;
}
else
{
lean_object* v_head_1628_; lean_object* v_tail_1629_; uint8_t v___x_1630_; 
v_head_1628_ = lean_ctor_get(v_x_1626_, 0);
lean_inc(v_head_1628_);
v_tail_1629_ = lean_ctor_get(v_x_1626_, 1);
lean_inc(v_tail_1629_);
lean_dec_ref_known(v_x_1626_, 2);
lean_inc_ref(v_g_1625_);
lean_inc_ref(v_u_1623_);
v___x_1630_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__3(v_u_1623_, v___x_1624_, v_g_1625_, v_head_1628_);
if (v___x_1630_ == 0)
{
lean_dec(v_tail_1629_);
lean_dec_ref(v_g_1625_);
lean_dec_ref(v_u_1623_);
return v___x_1630_;
}
else
{
v_x_1626_ = v_tail_1629_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4___boxed(lean_object* v_u_1632_, lean_object* v___x_1633_, lean_object* v_g_1634_, lean_object* v_x_1635_){
_start:
{
uint8_t v___x_864__boxed_1636_; uint8_t v_res_1637_; lean_object* v_r_1638_; 
v___x_864__boxed_1636_ = lean_unbox(v___x_1633_);
v_res_1637_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4(v_u_1632_, v___x_864__boxed_1636_, v_g_1634_, v_x_1635_);
v_r_1638_ = lean_box(v_res_1637_);
return v_r_1638_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5(lean_object* v___x_1639_, lean_object* v_g_1640_, lean_object* v___x_1641_, lean_object* v_x_1642_){
_start:
{
if (lean_obj_tag(v_x_1642_) == 0)
{
uint8_t v___x_1643_; 
lean_dec_ref(v_g_1640_);
v___x_1643_ = 1;
return v___x_1643_;
}
else
{
lean_object* v_head_1644_; lean_object* v_tail_1645_; uint8_t v___y_1647_; lean_object* v___x_1649_; lean_object* v_form_1650_; lean_object* v_dir_1651_; uint8_t v___y_1653_; lean_object* v___x_1660_; lean_object* v___x_1661_; lean_object* v___x_1662_; uint8_t v___x_1663_; 
v_head_1644_ = lean_ctor_get(v_x_1642_, 0);
lean_inc_n(v_head_1644_, 2);
v_tail_1645_ = lean_ctor_get(v_x_1642_, 1);
lean_inc(v_tail_1645_);
lean_dec_ref_known(v_x_1642_, 2);
v___x_1649_ = lp_TensorEngine_TensorEngine_Solver_row(v___x_1639_, v_head_1644_);
v_form_1650_ = lean_ctor_get(v___x_1649_, 0);
lean_inc_n(v_form_1650_, 2);
v_dir_1651_ = lean_ctor_get(v_g_1640_, 1);
lean_inc(v_dir_1651_);
v___x_1660_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_pointAt___boxed), 2, 1);
lean_closure_set(v___x_1660_, 0, v_dir_1651_);
v___x_1661_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1650_, v___x_1660_);
v___x_1662_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1663_ = l_Rat_instDecidableLe(v___x_1661_, v___x_1662_);
if (v___x_1663_ == 0)
{
lean_dec(v_form_1650_);
lean_dec_ref(v___x_1649_);
lean_dec(v_head_1644_);
v___y_1647_ = v___x_1663_;
goto v___jp_1646_;
}
else
{
lean_object* v___x_1664_; lean_object* v___x_1665_; uint8_t v___x_1666_; 
v___x_1664_ = l_List_lengthTR___redArg(v_form_1650_);
lean_dec(v_form_1650_);
v___x_1665_ = lean_unsigned_to_nat(2u);
v___x_1666_ = lean_nat_dec_lt(v___x_1664_, v___x_1665_);
lean_dec(v___x_1664_);
if (v___x_1666_ == 0)
{
lean_object* v_frozen_1667_; uint8_t v___x_1668_; 
v_frozen_1667_ = lean_ctor_get(v___x_1641_, 6);
v___x_1668_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_head_1644_, v_frozen_1667_);
lean_dec(v_head_1644_);
v___y_1653_ = v___x_1668_;
goto v___jp_1652_;
}
else
{
lean_dec(v_head_1644_);
v___y_1653_ = v___x_1666_;
goto v___jp_1652_;
}
}
v___jp_1646_:
{
if (v___y_1647_ == 0)
{
lean_dec(v_tail_1645_);
lean_dec_ref(v_g_1640_);
return v___y_1647_;
}
else
{
v_x_1642_ = v_tail_1645_;
goto _start;
}
}
v___jp_1652_:
{
if (v___y_1653_ == 0)
{
lean_object* v_form_1654_; lean_object* v___x_1655_; lean_object* v___x_1656_; lean_object* v___x_1657_; uint8_t v___x_1658_; 
v_form_1654_ = lean_ctor_get(v___x_1649_, 0);
lean_inc(v_form_1654_);
lean_dec_ref(v___x_1649_);
lean_inc(v_dir_1651_);
v___x_1655_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_pointAt___boxed), 2, 1);
lean_closure_set(v___x_1655_, 0, v_dir_1651_);
v___x_1656_ = lp_TensorEngine_TensorEngine_Solver_eval(v_form_1654_, v___x_1655_);
v___x_1657_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1658_ = l_instDecidableEqRat_decEq(v___x_1656_, v___x_1657_);
lean_dec_ref(v___x_1656_);
v___y_1647_ = v___x_1658_;
goto v___jp_1646_;
}
else
{
lean_dec_ref(v___x_1649_);
v_x_1642_ = v_tail_1645_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5___boxed(lean_object* v___x_1669_, lean_object* v_g_1670_, lean_object* v___x_1671_, lean_object* v_x_1672_){
_start:
{
uint8_t v_res_1673_; lean_object* v_r_1674_; 
v_res_1673_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5(v___x_1669_, v_g_1670_, v___x_1671_, v_x_1672_);
lean_dec_ref(v___x_1671_);
lean_dec(v___x_1669_);
v_r_1674_ = lean_box(v_res_1673_);
return v_r_1674_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2(lean_object* v_g_1675_, lean_object* v_x_1676_){
_start:
{
if (lean_obj_tag(v_x_1676_) == 0)
{
uint8_t v___x_1677_; 
v___x_1677_ = 0;
return v___x_1677_;
}
else
{
lean_object* v_head_1678_; lean_object* v_tail_1679_; lean_object* v_dir_1680_; lean_object* v___x_1681_; lean_object* v___x_1682_; uint8_t v___x_1683_; 
v_head_1678_ = lean_ctor_get(v_x_1676_, 0);
lean_inc(v_head_1678_);
v_tail_1679_ = lean_ctor_get(v_x_1676_, 1);
lean_inc(v_tail_1679_);
lean_dec_ref_known(v_x_1676_, 2);
v_dir_1680_ = lean_ctor_get(v_g_1675_, 1);
v___x_1681_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1682_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_dir_1680_, v_head_1678_);
v___x_1683_ = l_Rat_blt(v___x_1681_, v___x_1682_);
if (v___x_1683_ == 0)
{
v_x_1676_ = v_tail_1679_;
goto _start;
}
else
{
lean_dec(v_tail_1679_);
return v___x_1683_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2___boxed(lean_object* v_g_1685_, lean_object* v_x_1686_){
_start:
{
uint8_t v_res_1687_; lean_object* v_r_1688_; 
v_res_1687_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2(v_g_1685_, v_x_1686_);
lean_dec_ref(v_g_1685_);
v_r_1688_ = lean_box(v_res_1687_);
return v_r_1688_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1(lean_object* v_g_1689_, lean_object* v_x_1690_){
_start:
{
if (lean_obj_tag(v_x_1690_) == 0)
{
uint8_t v___x_1691_; 
v___x_1691_ = 1;
return v___x_1691_;
}
else
{
lean_object* v_head_1692_; lean_object* v_tail_1693_; uint8_t v___y_1695_; lean_object* v_pivot_1697_; lean_object* v_dir_1698_; uint8_t v___x_1699_; 
v_head_1692_ = lean_ctor_get(v_x_1690_, 0);
lean_inc(v_head_1692_);
v_tail_1693_ = lean_ctor_get(v_x_1690_, 1);
lean_inc(v_tail_1693_);
lean_dec_ref_known(v_x_1690_, 2);
v_pivot_1697_ = lean_ctor_get(v_g_1689_, 0);
v_dir_1698_ = lean_ctor_get(v_g_1689_, 1);
v___x_1699_ = lean_nat_dec_eq(v_head_1692_, v_pivot_1697_);
if (v___x_1699_ == 0)
{
lean_object* v___x_1700_; lean_object* v___x_1701_; uint8_t v___x_1702_; 
v___x_1700_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_dir_1698_, v_head_1692_);
v___x_1701_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1702_ = l_instDecidableEqRat_decEq(v___x_1700_, v___x_1701_);
lean_dec_ref(v___x_1700_);
v___y_1695_ = v___x_1702_;
goto v___jp_1694_;
}
else
{
lean_dec(v_head_1692_);
v___y_1695_ = v___x_1699_;
goto v___jp_1694_;
}
v___jp_1694_:
{
if (v___y_1695_ == 0)
{
lean_dec(v_tail_1693_);
return v___y_1695_;
}
else
{
v_x_1690_ = v_tail_1693_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1___boxed(lean_object* v_g_1703_, lean_object* v_x_1704_){
_start:
{
uint8_t v_res_1705_; lean_object* v_r_1706_; 
v_res_1705_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1(v_g_1703_, v_x_1704_);
lean_dec_ref(v_g_1703_);
v_r_1706_ = lean_box(v_res_1705_);
return v_r_1706_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0(lean_object* v_g_1707_, lean_object* v_x_1708_){
_start:
{
if (lean_obj_tag(v_x_1708_) == 0)
{
uint8_t v___x_1709_; 
v___x_1709_ = 1;
return v___x_1709_;
}
else
{
lean_object* v_head_1710_; lean_object* v_tail_1711_; lean_object* v_dir_1712_; lean_object* v___x_1713_; lean_object* v___x_1714_; uint8_t v___x_1715_; 
v_head_1710_ = lean_ctor_get(v_x_1708_, 0);
lean_inc(v_head_1710_);
v_tail_1711_ = lean_ctor_get(v_x_1708_, 1);
lean_inc(v_tail_1711_);
lean_dec_ref_known(v_x_1708_, 2);
v_dir_1712_ = lean_ctor_get(v_g_1707_, 1);
v___x_1713_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_dir_1712_, v_head_1710_);
v___x_1714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1715_ = l_instDecidableEqRat_decEq(v___x_1713_, v___x_1714_);
lean_dec_ref(v___x_1713_);
if (v___x_1715_ == 0)
{
lean_dec(v_tail_1711_);
return v___x_1715_;
}
else
{
v_x_1708_ = v_tail_1711_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0___boxed(lean_object* v_g_1717_, lean_object* v_x_1718_){
_start:
{
uint8_t v_res_1719_; lean_object* v_r_1720_; 
v_res_1719_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0(v_g_1717_, v_x_1718_);
lean_dec_ref(v_g_1717_);
v_r_1720_ = lean_box(v_res_1719_);
return v_r_1720_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_gaugeOk(lean_object* v_u_1721_, lean_object* v_g_1722_){
_start:
{
lean_object* v_lp_1723_; lean_object* v_disjunctions_1724_; lean_object* v_pivots_1725_; lean_object* v_rows_1726_; lean_object* v_pins_1727_; lean_object* v_loss_1728_; uint8_t v___y_1730_; lean_object* v___x_1741_; lean_object* v___x_1742_; uint8_t v___x_1743_; 
v_lp_1723_ = lean_ctor_get(v_u_1721_, 0);
v_disjunctions_1724_ = lean_ctor_get(v_u_1721_, 1);
lean_inc(v_disjunctions_1724_);
v_pivots_1725_ = lean_ctor_get(v_u_1721_, 3);
v_rows_1726_ = lean_ctor_get(v_lp_1723_, 1);
v_pins_1727_ = lean_ctor_get(v_lp_1723_, 3);
v_loss_1728_ = lean_ctor_get(v_lp_1723_, 7);
v___x_1741_ = l_List_lengthTR___redArg(v_rows_1726_);
v___x_1742_ = l_List_range(v___x_1741_);
lean_inc_ref(v_g_1722_);
v___x_1743_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__5(v_rows_1726_, v_g_1722_, v_lp_1723_, v___x_1742_);
if (v___x_1743_ == 0)
{
v___y_1730_ = v___x_1743_;
goto v___jp_1729_;
}
else
{
uint8_t v___x_1744_; 
lean_inc(v_pins_1727_);
v___x_1744_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0(v_g_1722_, v_pins_1727_);
v___y_1730_ = v___x_1744_;
goto v___jp_1729_;
}
v___jp_1729_:
{
if (v___y_1730_ == 0)
{
lean_dec(v_disjunctions_1724_);
lean_dec_ref(v_g_1722_);
lean_dec_ref(v_u_1721_);
return v___y_1730_;
}
else
{
uint8_t v___x_1731_; 
lean_inc(v_loss_1728_);
v___x_1731_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__0(v_g_1722_, v_loss_1728_);
if (v___x_1731_ == 0)
{
lean_dec(v_disjunctions_1724_);
lean_dec_ref(v_g_1722_);
lean_dec_ref(v_u_1721_);
return v___x_1731_;
}
else
{
uint8_t v___x_1732_; 
lean_inc(v_pivots_1725_);
v___x_1732_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__1(v_g_1722_, v_pivots_1725_);
if (v___x_1732_ == 0)
{
lean_dec(v_disjunctions_1724_);
lean_dec_ref(v_g_1722_);
lean_dec_ref(v_u_1721_);
return v___x_1732_;
}
else
{
lean_object* v_pivot_1733_; lean_object* v_dir_1734_; lean_object* v___x_1735_; lean_object* v___x_1736_; uint8_t v___x_1737_; 
v_pivot_1733_ = lean_ctor_get(v_g_1722_, 0);
v_dir_1734_ = lean_ctor_get(v_g_1722_, 1);
lean_inc(v_pivot_1733_);
v___x_1735_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_dir_1734_, v_pivot_1733_);
v___x_1736_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_1737_ = l_Rat_blt(v___x_1735_, v___x_1736_);
if (v___x_1737_ == 0)
{
lean_dec(v_disjunctions_1724_);
lean_dec_ref(v_g_1722_);
lean_dec_ref(v_u_1721_);
return v___x_1737_;
}
else
{
lean_object* v___x_1738_; uint8_t v___x_1739_; 
lean_inc_ref(v_lp_1723_);
v___x_1738_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_lp_1723_);
v___x_1739_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_gaugeOk_spec__2(v_g_1722_, v___x_1738_);
if (v___x_1739_ == 0)
{
lean_dec(v_disjunctions_1724_);
lean_dec_ref(v_g_1722_);
lean_dec_ref(v_u_1721_);
return v___x_1739_;
}
else
{
uint8_t v___x_1740_; 
v___x_1740_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_gaugeOk_spec__4(v_u_1721_, v___x_1739_, v_g_1722_, v_disjunctions_1724_);
return v___x_1740_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_gaugeOk___boxed(lean_object* v_u_1745_, lean_object* v_g_1746_){
_start:
{
uint8_t v_res_1747_; lean_object* v_r_1748_; 
v_res_1747_ = lp_TensorEngine_TensorEngine_Solver_gaugeOk(v_u_1745_, v_g_1746_);
v_r_1748_ = lean_box(v_res_1747_);
return v_r_1748_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2(lean_object* v_w_1749_, lean_object* v_x_1750_){
_start:
{
if (lean_obj_tag(v_x_1750_) == 0)
{
uint8_t v___x_1751_; 
lean_dec_ref(v_w_1749_);
v___x_1751_ = 1;
return v___x_1751_;
}
else
{
lean_object* v_head_1752_; lean_object* v_tail_1753_; lean_object* v_point_1754_; lean_object* v___x_1755_; uint8_t v___x_1756_; 
v_head_1752_ = lean_ctor_get(v_x_1750_, 0);
lean_inc(v_head_1752_);
v_tail_1753_ = lean_ctor_get(v_x_1750_, 1);
lean_inc(v_tail_1753_);
lean_dec_ref_known(v_x_1750_, 2);
v_point_1754_ = lean_ctor_get(v_w_1749_, 2);
lean_inc(v_point_1754_);
v___x_1755_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_pointAt___boxed), 2, 1);
lean_closure_set(v___x_1755_, 0, v_point_1754_);
v___x_1756_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_1752_, v___x_1755_);
if (v___x_1756_ == 0)
{
lean_dec(v_tail_1753_);
lean_dec_ref(v_w_1749_);
return v___x_1756_;
}
else
{
v_x_1750_ = v_tail_1753_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2___boxed(lean_object* v_w_1758_, lean_object* v_x_1759_){
_start:
{
uint8_t v_res_1760_; lean_object* v_r_1761_; 
v_res_1760_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2(v_w_1758_, v_x_1759_);
v_r_1761_ = lean_box(v_res_1760_);
return v_r_1761_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0(lean_object* v_w_1762_, lean_object* v___x_1763_, lean_object* v_x_1764_){
_start:
{
if (lean_obj_tag(v_x_1764_) == 0)
{
uint8_t v___x_1765_; 
v___x_1765_ = 1;
return v___x_1765_;
}
else
{
lean_object* v_head_1766_; lean_object* v_tail_1767_; lean_object* v_point_1768_; lean_object* v___x_1769_; lean_object* v___x_1770_; uint8_t v___x_1771_; 
v_head_1766_ = lean_ctor_get(v_x_1764_, 0);
lean_inc_n(v_head_1766_, 2);
v_tail_1767_ = lean_ctor_get(v_x_1764_, 1);
lean_inc(v_tail_1767_);
lean_dec_ref_known(v_x_1764_, 2);
v_point_1768_ = lean_ctor_get(v_w_1762_, 2);
v___x_1769_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_point_1768_, v_head_1766_);
v___x_1770_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v___x_1763_, v_head_1766_);
v___x_1771_ = l_instDecidableEqRat_decEq(v___x_1769_, v___x_1770_);
lean_dec_ref(v___x_1770_);
lean_dec_ref(v___x_1769_);
if (v___x_1771_ == 0)
{
lean_dec(v_tail_1767_);
return v___x_1771_;
}
else
{
v_x_1764_ = v_tail_1767_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0___boxed(lean_object* v_w_1773_, lean_object* v___x_1774_, lean_object* v_x_1775_){
_start:
{
uint8_t v_res_1776_; lean_object* v_r_1777_; 
v_res_1776_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0(v_w_1773_, v___x_1774_, v_x_1775_);
lean_dec_ref(v___x_1774_);
lean_dec_ref(v_w_1773_);
v_r_1777_ = lean_box(v_res_1776_);
return v_r_1777_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3(lean_object* v___x_1778_, lean_object* v_x_1779_){
_start:
{
if (lean_obj_tag(v_x_1779_) == 0)
{
uint8_t v___x_1780_; 
lean_dec(v___x_1778_);
v___x_1780_ = 0;
return v___x_1780_;
}
else
{
lean_object* v_head_1781_; lean_object* v_tail_1782_; lean_object* v___x_1783_; uint8_t v___x_1784_; 
v_head_1781_ = lean_ctor_get(v_x_1779_, 0);
lean_inc(v_head_1781_);
v_tail_1782_ = lean_ctor_get(v_x_1779_, 1);
lean_inc(v_tail_1782_);
lean_dec_ref_known(v_x_1779_, 2);
lean_inc(v___x_1778_);
v___x_1783_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_pointAt___boxed), 2, 1);
lean_closure_set(v___x_1783_, 0, v___x_1778_);
v___x_1784_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_1781_, v___x_1783_);
if (v___x_1784_ == 0)
{
v_x_1779_ = v_tail_1782_;
goto _start;
}
else
{
lean_dec(v_tail_1782_);
lean_dec(v___x_1778_);
return v___x_1784_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3___boxed(lean_object* v___x_1786_, lean_object* v_x_1787_){
_start:
{
uint8_t v_res_1788_; lean_object* v_r_1789_; 
v_res_1788_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3(v___x_1786_, v_x_1787_);
v_r_1789_ = lean_box(v_res_1788_);
return v_r_1789_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3(lean_object* v___x_1790_, lean_object* v_x_1791_){
_start:
{
if (lean_obj_tag(v_x_1791_) == 0)
{
uint8_t v___x_1792_; 
lean_dec(v___x_1790_);
v___x_1792_ = 1;
return v___x_1792_;
}
else
{
lean_object* v_head_1793_; lean_object* v_tail_1794_; uint8_t v___x_1795_; 
v_head_1793_ = lean_ctor_get(v_x_1791_, 0);
lean_inc(v_head_1793_);
v_tail_1794_ = lean_ctor_get(v_x_1791_, 1);
lean_inc(v_tail_1794_);
lean_dec_ref_known(v_x_1791_, 2);
lean_inc(v___x_1790_);
v___x_1795_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3_spec__3(v___x_1790_, v_head_1793_);
if (v___x_1795_ == 0)
{
lean_dec(v_tail_1794_);
lean_dec(v___x_1790_);
return v___x_1795_;
}
else
{
v_x_1791_ = v_tail_1794_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3___boxed(lean_object* v___x_1797_, lean_object* v_x_1798_){
_start:
{
uint8_t v_res_1799_; lean_object* v_r_1800_; 
v_res_1799_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3(v___x_1797_, v_x_1798_);
v_r_1800_ = lean_box(v_res_1799_);
return v_r_1800_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1(lean_object* v_w_1801_, lean_object* v_u_1802_, lean_object* v_x_1803_){
_start:
{
if (lean_obj_tag(v_x_1803_) == 0)
{
uint8_t v___x_1804_; 
v___x_1804_ = 1;
return v___x_1804_;
}
else
{
lean_object* v_head_1805_; lean_object* v_tail_1806_; uint8_t v___y_1808_; lean_object* v_pivot_1810_; lean_object* v_point_1811_; uint8_t v___x_1812_; 
v_head_1805_ = lean_ctor_get(v_x_1803_, 0);
lean_inc(v_head_1805_);
v_tail_1806_ = lean_ctor_get(v_x_1803_, 1);
lean_inc(v_tail_1806_);
lean_dec_ref_known(v_x_1803_, 2);
v_pivot_1810_ = lean_ctor_get(v_w_1801_, 0);
v_point_1811_ = lean_ctor_get(v_w_1801_, 2);
v___x_1812_ = lean_nat_dec_eq(v_head_1805_, v_pivot_1810_);
if (v___x_1812_ == 0)
{
lean_object* v_lp_1813_; lean_object* v___x_1814_; lean_object* v___x_1815_; uint8_t v___x_1816_; 
v_lp_1813_ = lean_ctor_get(v_u_1802_, 0);
lean_inc(v_head_1805_);
v___x_1814_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_point_1811_, v_head_1805_);
v___x_1815_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_lp_1813_, v_head_1805_);
v___x_1816_ = l_instDecidableEqRat_decEq(v___x_1814_, v___x_1815_);
lean_dec_ref(v___x_1815_);
lean_dec_ref(v___x_1814_);
v___y_1808_ = v___x_1816_;
goto v___jp_1807_;
}
else
{
lean_dec(v_head_1805_);
v___y_1808_ = v___x_1812_;
goto v___jp_1807_;
}
v___jp_1807_:
{
if (v___y_1808_ == 0)
{
lean_dec(v_tail_1806_);
return v___y_1808_;
}
else
{
v_x_1803_ = v_tail_1806_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1___boxed(lean_object* v_w_1817_, lean_object* v_u_1818_, lean_object* v_x_1819_){
_start:
{
uint8_t v_res_1820_; lean_object* v_r_1821_; 
v_res_1820_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1(v_w_1817_, v_u_1818_, v_x_1819_);
lean_dec_ref(v_u_1818_);
lean_dec_ref(v_w_1817_);
v_r_1821_ = lean_box(v_res_1820_);
return v_r_1821_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_tradeoffOk(lean_object* v_u_1822_, lean_object* v_w_1823_){
_start:
{
lean_object* v_lp_1824_; lean_object* v_disjunctions_1825_; lean_object* v_pivots_1826_; lean_object* v_rows_1827_; lean_object* v_pins_1828_; uint8_t v___y_1830_; uint8_t v___x_1842_; 
v_lp_1824_ = lean_ctor_get(v_u_1822_, 0);
lean_inc_ref(v_lp_1824_);
v_disjunctions_1825_ = lean_ctor_get(v_u_1822_, 1);
v_pivots_1826_ = lean_ctor_get(v_u_1822_, 3);
lean_inc(v_pivots_1826_);
v_rows_1827_ = lean_ctor_get(v_lp_1824_, 1);
v_pins_1828_ = lean_ctor_get(v_lp_1824_, 3);
lean_inc(v_rows_1827_);
lean_inc_ref(v_w_1823_);
v___x_1842_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__2(v_w_1823_, v_rows_1827_);
if (v___x_1842_ == 0)
{
v___y_1830_ = v___x_1842_;
goto v___jp_1829_;
}
else
{
lean_object* v_point_1843_; uint8_t v___x_1844_; 
v_point_1843_ = lean_ctor_get(v_w_1823_, 2);
lean_inc(v_disjunctions_1825_);
lean_inc(v_point_1843_);
v___x_1844_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_tradeoffOk_spec__3(v_point_1843_, v_disjunctions_1825_);
v___y_1830_ = v___x_1844_;
goto v___jp_1829_;
}
v___jp_1829_:
{
if (v___y_1830_ == 0)
{
lean_dec(v_pivots_1826_);
lean_dec_ref(v_lp_1824_);
lean_dec_ref(v_w_1823_);
lean_dec_ref(v_u_1822_);
return v___y_1830_;
}
else
{
uint8_t v___x_1831_; 
lean_inc(v_pins_1828_);
v___x_1831_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__0(v_w_1823_, v_lp_1824_, v_pins_1828_);
if (v___x_1831_ == 0)
{
lean_dec(v_pivots_1826_);
lean_dec_ref(v_lp_1824_);
lean_dec_ref(v_w_1823_);
lean_dec_ref(v_u_1822_);
return v___x_1831_;
}
else
{
uint8_t v___x_1832_; 
v___x_1832_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_tradeoffOk_spec__1(v_w_1823_, v_u_1822_, v_pivots_1826_);
lean_dec_ref(v_u_1822_);
if (v___x_1832_ == 0)
{
lean_dec_ref(v_lp_1824_);
lean_dec_ref(v_w_1823_);
return v___x_1832_;
}
else
{
lean_object* v_pivot_1833_; lean_object* v_partner_1834_; lean_object* v_point_1835_; lean_object* v___x_1836_; lean_object* v___x_1837_; uint8_t v___x_1838_; 
v_pivot_1833_ = lean_ctor_get(v_w_1823_, 0);
lean_inc(v_pivot_1833_);
v_partner_1834_ = lean_ctor_get(v_w_1823_, 1);
lean_inc_n(v_partner_1834_, 2);
v_point_1835_ = lean_ctor_get(v_w_1823_, 2);
lean_inc(v_point_1835_);
lean_dec_ref(v_w_1823_);
v___x_1836_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_lp_1824_, v_partner_1834_);
v___x_1837_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_point_1835_, v_partner_1834_);
v___x_1838_ = l_Rat_blt(v___x_1836_, v___x_1837_);
if (v___x_1838_ == 0)
{
lean_dec(v_point_1835_);
lean_dec(v_pivot_1833_);
lean_dec_ref(v_lp_1824_);
return v___x_1838_;
}
else
{
lean_object* v___x_1839_; lean_object* v___x_1840_; uint8_t v___x_1841_; 
lean_inc(v_pivot_1833_);
v___x_1839_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_point_1835_, v_pivot_1833_);
lean_dec(v_point_1835_);
v___x_1840_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_lp_1824_, v_pivot_1833_);
lean_dec_ref(v_lp_1824_);
v___x_1841_ = l_Rat_blt(v___x_1839_, v___x_1840_);
return v___x_1841_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_tradeoffOk___boxed(lean_object* v_u_1845_, lean_object* v_w_1846_){
_start:
{
uint8_t v_res_1847_; lean_object* v_r_1848_; 
v_res_1847_ = lp_TensorEngine_TensorEngine_Solver_tradeoffOk(v_u_1845_, v_w_1846_);
v_r_1848_ = lean_box(v_res_1847_);
return v_r_1848_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0(lean_object* v___x_1849_, lean_object* v_u_1850_, lean_object* v_x_1851_){
_start:
{
if (lean_obj_tag(v_x_1851_) == 0)
{
uint8_t v___x_1852_; 
lean_dec_ref(v_u_1850_);
v___x_1852_ = 1;
return v___x_1852_;
}
else
{
lean_object* v_head_1853_; lean_object* v_tail_1854_; lean_object* v___x_1856_; uint8_t v_isShared_1857_; uint8_t v_isSharedCheck_1882_; 
v_head_1853_ = lean_ctor_get(v_x_1851_, 0);
v_tail_1854_ = lean_ctor_get(v_x_1851_, 1);
v_isSharedCheck_1882_ = !lean_is_exclusive(v_x_1851_);
if (v_isSharedCheck_1882_ == 0)
{
v___x_1856_ = v_x_1851_;
v_isShared_1857_ = v_isSharedCheck_1882_;
goto v_resetjp_1855_;
}
else
{
lean_inc(v_tail_1854_);
lean_inc(v_head_1853_);
lean_dec(v_x_1851_);
v___x_1856_ = lean_box(0);
v_isShared_1857_ = v_isSharedCheck_1882_;
goto v_resetjp_1855_;
}
v_resetjp_1855_:
{
lean_object* v___x_1858_; 
lean_inc(v_head_1853_);
v___x_1858_ = l_List_get_x3fInternal___redArg(v___x_1849_, v_head_1853_);
if (lean_obj_tag(v___x_1858_) == 1)
{
lean_object* v_val_1859_; uint8_t v___y_1861_; lean_object* v_lp_1864_; lean_object* v___x_1865_; lean_object* v___x_1866_; 
v_val_1859_ = lean_ctor_get(v___x_1858_, 0);
lean_inc(v_val_1859_);
lean_dec_ref_known(v___x_1858_, 1);
v_lp_1864_ = lean_ctor_get(v_u_1850_, 0);
lean_inc_ref(v_lp_1864_);
v___x_1865_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_lp_1864_);
lean_inc(v_head_1853_);
v___x_1866_ = l_List_get_x3fInternal___redArg(v___x_1865_, v_head_1853_);
if (lean_obj_tag(v___x_1866_) == 1)
{
lean_object* v_val_1867_; lean_object* v_form_1868_; lean_object* v_extra_1869_; lean_object* v___x_1870_; lean_object* v___x_1871_; lean_object* v___x_1872_; lean_object* v___x_1874_; 
v_val_1867_ = lean_ctor_get(v___x_1866_, 0);
lean_inc(v_val_1867_);
lean_dec_ref_known(v___x_1866_, 1);
v_form_1868_ = lean_ctor_get(v_val_1859_, 0);
v_extra_1869_ = lean_ctor_get(v_val_1859_, 1);
v___x_1870_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_1871_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1871_, 0, v_val_1867_);
lean_ctor_set(v___x_1871_, 1, v___x_1870_);
v___x_1872_ = lean_box(0);
if (v_isShared_1857_ == 0)
{
lean_ctor_set(v___x_1856_, 1, v___x_1872_);
lean_ctor_set(v___x_1856_, 0, v___x_1871_);
v___x_1874_ = v___x_1856_;
goto v_reusejp_1873_;
}
else
{
lean_object* v_reuseFailAlloc_1879_; 
v_reuseFailAlloc_1879_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1879_, 0, v___x_1871_);
lean_ctor_set(v_reuseFailAlloc_1879_, 1, v___x_1872_);
v___x_1874_ = v_reuseFailAlloc_1879_;
goto v_reusejp_1873_;
}
v_reusejp_1873_:
{
uint8_t v___x_1875_; 
v___x_1875_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v_form_1868_, v___x_1874_);
lean_dec_ref(v___x_1874_);
if (v___x_1875_ == 0)
{
lean_dec(v___x_1865_);
lean_dec(v_head_1853_);
v___y_1861_ = v___x_1875_;
goto v___jp_1860_;
}
else
{
lean_object* v___x_1876_; lean_object* v___x_1877_; uint8_t v___x_1878_; 
v___x_1876_ = ((lean_object*)(lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0));
lean_inc(v___x_1865_);
v___x_1877_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v___x_1865_, v___x_1865_, v_head_1853_, v___x_1876_);
lean_dec(v___x_1865_);
v___x_1878_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_extra_1869_, v___x_1877_);
lean_dec(v___x_1877_);
v___y_1861_ = v___x_1878_;
goto v___jp_1860_;
}
}
}
else
{
uint8_t v___x_1880_; 
lean_dec(v___x_1866_);
lean_dec(v___x_1865_);
lean_dec(v_val_1859_);
lean_del_object(v___x_1856_);
lean_dec(v_tail_1854_);
lean_dec(v_head_1853_);
lean_dec_ref(v_u_1850_);
v___x_1880_ = 0;
return v___x_1880_;
}
v___jp_1860_:
{
if (v___y_1861_ == 0)
{
lean_dec(v_val_1859_);
lean_dec(v_tail_1854_);
lean_dec_ref(v_u_1850_);
return v___y_1861_;
}
else
{
uint8_t v___x_1862_; 
lean_inc_ref(v_u_1850_);
v___x_1862_ = lp_TensorEngine_TensorEngine_Solver_bndOk(v_u_1850_, v_val_1859_);
if (v___x_1862_ == 0)
{
lean_dec(v_tail_1854_);
lean_dec_ref(v_u_1850_);
return v___x_1862_;
}
else
{
v_x_1851_ = v_tail_1854_;
goto _start;
}
}
}
}
else
{
uint8_t v___x_1881_; 
lean_dec(v___x_1858_);
lean_del_object(v___x_1856_);
lean_dec(v_tail_1854_);
lean_dec(v_head_1853_);
lean_dec_ref(v_u_1850_);
v___x_1881_ = 0;
return v___x_1881_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0___boxed(lean_object* v___x_1883_, lean_object* v_u_1884_, lean_object* v_x_1885_){
_start:
{
uint8_t v_res_1886_; lean_object* v_r_1887_; 
v_res_1886_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0(v___x_1883_, v_u_1884_, v_x_1885_);
lean_dec(v___x_1883_);
v_r_1887_ = lean_box(v_res_1886_);
return v_r_1887_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_lexOk(lean_object* v_u_1888_){
_start:
{
lean_object* v_lp_1889_; lean_object* v_lex_1890_; lean_object* v___x_1891_; lean_object* v___x_1892_; lean_object* v___x_1893_; uint8_t v___x_1894_; 
v_lp_1889_ = lean_ctor_get(v_u_1888_, 0);
v_lex_1890_ = lean_ctor_get(v_u_1888_, 2);
lean_inc(v_lex_1890_);
v___x_1891_ = l_List_lengthTR___redArg(v_lex_1890_);
lean_inc_ref(v_lp_1889_);
v___x_1892_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_lp_1889_);
v___x_1893_ = l_List_lengthTR___redArg(v___x_1892_);
lean_dec(v___x_1892_);
v___x_1894_ = lean_nat_dec_eq(v___x_1891_, v___x_1893_);
lean_dec(v___x_1893_);
if (v___x_1894_ == 0)
{
lean_dec(v___x_1891_);
lean_dec(v_lex_1890_);
lean_dec_ref(v_u_1888_);
return v___x_1894_;
}
else
{
lean_object* v___x_1895_; uint8_t v___x_1896_; 
v___x_1895_ = l_List_range(v___x_1891_);
v___x_1896_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_lexOk_spec__0(v_lex_1890_, v_u_1888_, v___x_1895_);
lean_dec(v_lex_1890_);
return v___x_1896_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_lexOk___boxed(lean_object* v_u_1897_){
_start:
{
uint8_t v_res_1898_; lean_object* v_r_1899_; 
v_res_1898_ = lp_TensorEngine_TensorEngine_Solver_lexOk(v_u_1897_);
v_r_1899_ = lean_box(v_res_1898_);
return v_r_1899_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0(lean_object* v_a_1900_, lean_object* v_a_1901_, lean_object* v_a_1902_){
_start:
{
if (lean_obj_tag(v_a_1901_) == 0)
{
return v_a_1902_;
}
else
{
lean_object* v_head_1903_; lean_object* v_tail_1904_; uint8_t v___x_1905_; 
v_head_1903_ = lean_ctor_get(v_a_1901_, 0);
v_tail_1904_ = lean_ctor_get(v_a_1901_, 1);
v___x_1905_ = lean_nat_dec_eq(v_head_1903_, v_a_1900_);
if (v___x_1905_ == 0)
{
lean_object* v___x_1906_; lean_object* v___x_1907_; 
v___x_1906_ = lean_unsigned_to_nat(1u);
v___x_1907_ = lean_nat_add(v_a_1902_, v___x_1906_);
lean_dec(v_a_1902_);
v_a_1901_ = v_tail_1904_;
v_a_1902_ = v___x_1907_;
goto _start;
}
else
{
return v_a_1902_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0___boxed(lean_object* v_a_1909_, lean_object* v_a_1910_, lean_object* v_a_1911_){
_start:
{
lean_object* v_res_1912_; 
v_res_1912_ = lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0(v_a_1909_, v_a_1910_, v_a_1911_);
lean_dec(v_a_1910_);
lean_dec(v_a_1909_);
return v_res_1912_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(lean_object* v_a_1913_, lean_object* v_l_1914_){
_start:
{
lean_object* v___x_1915_; lean_object* v___x_1916_; 
v___x_1915_ = lean_unsigned_to_nat(0u);
v___x_1916_ = lp_TensorEngine_List_findIdx_go___at___00List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0_spec__0(v_a_1913_, v_l_1914_, v___x_1915_);
return v___x_1916_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0___boxed(lean_object* v_a_1917_, lean_object* v_l_1918_){
_start:
{
lean_object* v_res_1919_; 
v_res_1919_ = lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(v_a_1917_, v_l_1918_);
lean_dec(v_l_1918_);
lean_dec(v_a_1917_);
return v_res_1919_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1(lean_object* v___x_1920_, lean_object* v_x_1921_){
_start:
{
if (lean_obj_tag(v_x_1921_) == 0)
{
uint8_t v___x_1922_; 
v___x_1922_ = 1;
return v___x_1922_;
}
else
{
lean_object* v_head_1923_; lean_object* v_tail_1924_; lean_object* v___x_1925_; lean_object* v___x_1926_; lean_object* v___x_1927_; uint8_t v___x_1928_; 
v_head_1923_ = lean_ctor_get(v_x_1921_, 0);
lean_inc_n(v_head_1923_, 2);
v_tail_1924_ = lean_ctor_get(v_x_1921_, 1);
lean_inc(v_tail_1924_);
lean_dec_ref_known(v_x_1921_, 2);
v___x_1925_ = lean_unsigned_to_nat(0u);
v___x_1926_ = l_List_getD___redArg(v___x_1920_, v_head_1923_, v___x_1925_);
v___x_1927_ = lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(v___x_1926_, v___x_1920_);
lean_dec(v___x_1926_);
v___x_1928_ = lean_nat_dec_eq(v___x_1927_, v_head_1923_);
lean_dec(v_head_1923_);
lean_dec(v___x_1927_);
if (v___x_1928_ == 0)
{
lean_dec(v_tail_1924_);
return v___x_1928_;
}
else
{
v_x_1921_ = v_tail_1924_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1___boxed(lean_object* v___x_1930_, lean_object* v_x_1931_){
_start:
{
uint8_t v_res_1932_; lean_object* v_r_1933_; 
v_res_1932_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1(v___x_1930_, v_x_1931_);
lean_dec(v___x_1930_);
v_r_1933_ = lean_box(v_res_1932_);
return v_r_1933_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_pivotsOk(lean_object* v_u_1934_){
_start:
{
lean_object* v_pivots_1935_; lean_object* v___x_1936_; lean_object* v___x_1937_; uint8_t v___x_1938_; 
v_pivots_1935_ = lean_ctor_get(v_u_1934_, 3);
v___x_1936_ = l_List_lengthTR___redArg(v_pivots_1935_);
v___x_1937_ = l_List_range(v___x_1936_);
v___x_1938_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_pivotsOk_spec__1(v_pivots_1935_, v___x_1937_);
return v___x_1938_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_pivotsOk___boxed(lean_object* v_u_1939_){
_start:
{
uint8_t v_res_1940_; lean_object* v_r_1941_; 
v_res_1940_ = lp_TensorEngine_TensorEngine_Solver_pivotsOk(v_u_1939_);
lean_dec_ref(v_u_1939_);
v_r_1941_ = lean_box(v_res_1940_);
return v_r_1941_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5(lean_object* v_p_1942_, lean_object* v_x_1943_){
_start:
{
if (lean_obj_tag(v_x_1943_) == 0)
{
uint8_t v___x_1944_; 
v___x_1944_ = 0;
return v___x_1944_;
}
else
{
lean_object* v_head_1945_; lean_object* v_tail_1946_; lean_object* v_pivot_1947_; uint8_t v___x_1948_; 
v_head_1945_ = lean_ctor_get(v_x_1943_, 0);
v_tail_1946_ = lean_ctor_get(v_x_1943_, 1);
v_pivot_1947_ = lean_ctor_get(v_head_1945_, 0);
v___x_1948_ = lean_nat_dec_eq(v_pivot_1947_, v_p_1942_);
if (v___x_1948_ == 0)
{
v_x_1943_ = v_tail_1946_;
goto _start;
}
else
{
return v___x_1948_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5___boxed(lean_object* v_p_1950_, lean_object* v_x_1951_){
_start:
{
uint8_t v_res_1952_; lean_object* v_r_1953_; 
v_res_1952_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5(v_p_1950_, v_x_1951_);
lean_dec(v_x_1951_);
lean_dec(v_p_1950_);
v_r_1953_ = lean_box(v_res_1952_);
return v_r_1953_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4(lean_object* v_p_1954_, lean_object* v_x_1955_){
_start:
{
if (lean_obj_tag(v_x_1955_) == 0)
{
uint8_t v___x_1956_; 
v___x_1956_ = 0;
return v___x_1956_;
}
else
{
lean_object* v_head_1957_; lean_object* v_tail_1958_; lean_object* v_pivot_1959_; uint8_t v___x_1960_; 
v_head_1957_ = lean_ctor_get(v_x_1955_, 0);
v_tail_1958_ = lean_ctor_get(v_x_1955_, 1);
v_pivot_1959_ = lean_ctor_get(v_head_1957_, 0);
v___x_1960_ = lean_nat_dec_eq(v_pivot_1959_, v_p_1954_);
if (v___x_1960_ == 0)
{
v_x_1955_ = v_tail_1958_;
goto _start;
}
else
{
return v___x_1960_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4___boxed(lean_object* v_p_1962_, lean_object* v_x_1963_){
_start:
{
uint8_t v_res_1964_; lean_object* v_r_1965_; 
v_res_1964_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4(v_p_1962_, v_x_1963_);
lean_dec(v_x_1963_);
lean_dec(v_p_1962_);
v_r_1965_ = lean_box(v_res_1964_);
return v_r_1965_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6(lean_object* v_p_1966_, lean_object* v___x_1967_, lean_object* v_x_1968_){
_start:
{
if (lean_obj_tag(v_x_1968_) == 0)
{
uint8_t v___x_1969_; 
lean_dec(v___x_1967_);
lean_dec(v_p_1966_);
v___x_1969_ = 0;
return v___x_1969_;
}
else
{
lean_object* v_head_1970_; lean_object* v_tail_1971_; lean_object* v___x_1973_; uint8_t v_isShared_1974_; uint8_t v_isSharedCheck_1991_; 
v_head_1970_ = lean_ctor_get(v_x_1968_, 0);
v_tail_1971_ = lean_ctor_get(v_x_1968_, 1);
v_isSharedCheck_1991_ = !lean_is_exclusive(v_x_1968_);
if (v_isSharedCheck_1991_ == 0)
{
v___x_1973_ = v_x_1968_;
v_isShared_1974_ = v_isSharedCheck_1991_;
goto v_resetjp_1972_;
}
else
{
lean_inc(v_tail_1971_);
lean_inc(v_head_1970_);
lean_dec(v_x_1968_);
v___x_1973_ = lean_box(0);
v_isShared_1974_ = v_isSharedCheck_1991_;
goto v_resetjp_1972_;
}
v_resetjp_1972_:
{
uint8_t v___y_1976_; lean_object* v_form_1978_; lean_object* v_extra_1979_; lean_object* v___x_1980_; lean_object* v___x_1981_; lean_object* v___x_1982_; lean_object* v___x_1984_; 
v_form_1978_ = lean_ctor_get(v_head_1970_, 0);
lean_inc(v_form_1978_);
v_extra_1979_ = lean_ctor_get(v_head_1970_, 1);
lean_inc(v_extra_1979_);
lean_dec(v_head_1970_);
v___x_1980_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1);
lean_inc(v_p_1966_);
v___x_1981_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1981_, 0, v_p_1966_);
lean_ctor_set(v___x_1981_, 1, v___x_1980_);
v___x_1982_ = lean_box(0);
if (v_isShared_1974_ == 0)
{
lean_ctor_set(v___x_1973_, 1, v___x_1982_);
lean_ctor_set(v___x_1973_, 0, v___x_1981_);
v___x_1984_ = v___x_1973_;
goto v_reusejp_1983_;
}
else
{
lean_object* v_reuseFailAlloc_1990_; 
v_reuseFailAlloc_1990_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1990_, 0, v___x_1981_);
lean_ctor_set(v_reuseFailAlloc_1990_, 1, v___x_1982_);
v___x_1984_ = v_reuseFailAlloc_1990_;
goto v_reusejp_1983_;
}
v___jp_1975_:
{
if (v___y_1976_ == 0)
{
v_x_1968_ = v_tail_1971_;
goto _start;
}
else
{
lean_dec(v_tail_1971_);
lean_dec(v___x_1967_);
lean_dec(v_p_1966_);
return v___y_1976_;
}
}
v_reusejp_1983_:
{
uint8_t v___x_1985_; 
v___x_1985_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v_form_1978_, v___x_1984_);
lean_dec_ref(v___x_1984_);
lean_dec(v_form_1978_);
if (v___x_1985_ == 0)
{
lean_dec(v_extra_1979_);
v___y_1976_ = v___x_1985_;
goto v___jp_1975_;
}
else
{
lean_object* v___x_1986_; lean_object* v___x_1987_; lean_object* v___x_1988_; uint8_t v___x_1989_; 
v___x_1986_ = lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(v_p_1966_, v___x_1967_);
v___x_1987_ = ((lean_object*)(lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0));
lean_inc(v___x_1967_);
v___x_1988_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v___x_1967_, v___x_1967_, v___x_1986_, v___x_1987_);
v___x_1989_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_extra_1979_, v___x_1988_);
lean_dec(v___x_1988_);
lean_dec(v_extra_1979_);
v___y_1976_ = v___x_1989_;
goto v___jp_1975_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6___boxed(lean_object* v_p_1992_, lean_object* v___x_1993_, lean_object* v_x_1994_){
_start:
{
uint8_t v_res_1995_; lean_object* v_r_1996_; 
v_res_1995_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6(v_p_1992_, v___x_1993_, v_x_1994_);
v_r_1996_ = lean_box(v_res_1995_);
return v_r_1996_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7(lean_object* v_u_1997_, lean_object* v___x_1998_, lean_object* v_x_1999_){
_start:
{
if (lean_obj_tag(v_x_1999_) == 0)
{
uint8_t v___x_2000_; 
lean_dec(v___x_1998_);
lean_dec_ref(v_u_1997_);
v___x_2000_ = 1;
return v___x_2000_;
}
else
{
lean_object* v_head_2001_; lean_object* v_tail_2002_; lean_object* v_bounds_2003_; lean_object* v_gauge_2004_; lean_object* v_tradeoffs_2005_; uint8_t v___y_2007_; uint8_t v___x_2011_; 
v_head_2001_ = lean_ctor_get(v_x_1999_, 0);
lean_inc(v_head_2001_);
v_tail_2002_ = lean_ctor_get(v_x_1999_, 1);
lean_inc(v_tail_2002_);
lean_dec_ref_known(v_x_1999_, 2);
v_bounds_2003_ = lean_ctor_get(v_u_1997_, 4);
v_gauge_2004_ = lean_ctor_get(v_u_1997_, 5);
v_tradeoffs_2005_ = lean_ctor_get(v_u_1997_, 6);
v___x_2011_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5(v_head_2001_, v_gauge_2004_);
if (v___x_2011_ == 0)
{
uint8_t v___x_2012_; 
lean_inc(v_bounds_2003_);
lean_inc(v___x_1998_);
lean_inc(v_head_2001_);
v___x_2012_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6(v_head_2001_, v___x_1998_, v_bounds_2003_);
v___y_2007_ = v___x_2012_;
goto v___jp_2006_;
}
else
{
v___y_2007_ = v___x_2011_;
goto v___jp_2006_;
}
v___jp_2006_:
{
if (v___y_2007_ == 0)
{
uint8_t v___x_2008_; 
v___x_2008_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4(v_head_2001_, v_tradeoffs_2005_);
lean_dec(v_head_2001_);
if (v___x_2008_ == 0)
{
lean_dec(v_tail_2002_);
lean_dec(v___x_1998_);
lean_dec_ref(v_u_1997_);
return v___x_2008_;
}
else
{
v_x_1999_ = v_tail_2002_;
goto _start;
}
}
else
{
lean_dec(v_head_2001_);
v_x_1999_ = v_tail_2002_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7___boxed(lean_object* v_u_2013_, lean_object* v___x_2014_, lean_object* v_x_2015_){
_start:
{
uint8_t v_res_2016_; lean_object* v_r_2017_; 
v_res_2016_ = lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7(v_u_2013_, v___x_2014_, v_x_2015_);
v_r_2017_ = lean_box(v_res_2016_);
return v_r_2017_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7(lean_object* v___x_2018_, lean_object* v_u_2019_, lean_object* v_x_2020_){
_start:
{
if (lean_obj_tag(v_x_2020_) == 0)
{
uint8_t v___x_2021_; 
lean_dec_ref(v_u_2019_);
lean_dec(v___x_2018_);
v___x_2021_ = 1;
return v___x_2021_;
}
else
{
lean_object* v_head_2022_; lean_object* v_tail_2023_; lean_object* v_bounds_2024_; lean_object* v_gauge_2025_; lean_object* v_tradeoffs_2026_; uint8_t v___y_2028_; uint8_t v___x_2032_; 
v_head_2022_ = lean_ctor_get(v_x_2020_, 0);
lean_inc(v_head_2022_);
v_tail_2023_ = lean_ctor_get(v_x_2020_, 1);
lean_inc(v_tail_2023_);
lean_dec_ref_known(v_x_2020_, 2);
v_bounds_2024_ = lean_ctor_get(v_u_2019_, 4);
v_gauge_2025_ = lean_ctor_get(v_u_2019_, 5);
v_tradeoffs_2026_ = lean_ctor_get(v_u_2019_, 6);
v___x_2032_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__5(v_head_2022_, v_gauge_2025_);
if (v___x_2032_ == 0)
{
uint8_t v___x_2033_; 
lean_inc(v_bounds_2024_);
lean_inc(v___x_2018_);
lean_inc(v_head_2022_);
v___x_2033_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__6(v_head_2022_, v___x_2018_, v_bounds_2024_);
v___y_2028_ = v___x_2033_;
goto v___jp_2027_;
}
else
{
v___y_2028_ = v___x_2032_;
goto v___jp_2027_;
}
v___jp_2027_:
{
if (v___y_2028_ == 0)
{
uint8_t v___x_2029_; 
v___x_2029_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__4(v_head_2022_, v_tradeoffs_2026_);
lean_dec(v_head_2022_);
if (v___x_2029_ == 0)
{
lean_dec(v_tail_2023_);
lean_dec_ref(v_u_2019_);
lean_dec(v___x_2018_);
return v___x_2029_;
}
else
{
uint8_t v___x_2030_; 
v___x_2030_ = lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7(v_u_2019_, v___x_2018_, v_tail_2023_);
return v___x_2030_;
}
}
else
{
uint8_t v___x_2031_; 
lean_dec(v_head_2022_);
v___x_2031_ = lp_TensorEngine_List_all___at___00List_all___at___00TensorEngine_Solver_uniqueOk_spec__7_spec__7(v_u_2019_, v___x_2018_, v_tail_2023_);
return v___x_2031_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7___boxed(lean_object* v___x_2034_, lean_object* v_u_2035_, lean_object* v_x_2036_){
_start:
{
uint8_t v_res_2037_; lean_object* v_r_2038_; 
v_res_2037_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7(v___x_2034_, v_u_2035_, v_x_2036_);
v_r_2038_ = lean_box(v_res_2037_);
return v_r_2038_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10(lean_object* v___x_2039_, lean_object* v___x_2040_, lean_object* v___x_2041_, lean_object* v_x_2042_){
_start:
{
if (lean_obj_tag(v_x_2042_) == 0)
{
uint8_t v___x_2043_; 
lean_dec_ref(v___x_2041_);
v___x_2043_ = 1;
return v___x_2043_;
}
else
{
lean_object* v_head_2044_; lean_object* v_tail_2045_; lean_object* v___x_2046_; uint8_t v___x_2047_; 
v_head_2044_ = lean_ctor_get(v_x_2042_, 0);
lean_inc(v_head_2044_);
v_tail_2045_ = lean_ctor_get(v_x_2042_, 1);
lean_inc(v_tail_2045_);
lean_dec_ref_known(v_x_2042_, 2);
lean_inc_ref(v___x_2041_);
v___x_2046_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_2046_, 0, v___x_2041_);
v___x_2047_ = lp_TensorEngine_TensorEngine_Solver_boundOk(v___x_2039_, v___x_2040_, v___x_2046_, v_head_2044_);
if (v___x_2047_ == 0)
{
lean_dec(v_tail_2045_);
lean_dec_ref(v___x_2041_);
return v___x_2047_;
}
else
{
v_x_2042_ = v_tail_2045_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10___boxed(lean_object* v___x_2049_, lean_object* v___x_2050_, lean_object* v___x_2051_, lean_object* v_x_2052_){
_start:
{
uint8_t v_res_2053_; lean_object* v_r_2054_; 
v_res_2053_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10(v___x_2049_, v___x_2050_, v___x_2051_, v_x_2052_);
lean_dec(v___x_2050_);
lean_dec(v___x_2049_);
v_r_2054_ = lean_box(v_res_2053_);
return v_r_2054_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1(lean_object* v_u_2055_, lean_object* v_x_2056_){
_start:
{
if (lean_obj_tag(v_x_2056_) == 0)
{
uint8_t v___x_2057_; 
lean_dec_ref(v_u_2055_);
v___x_2057_ = 1;
return v___x_2057_;
}
else
{
lean_object* v_head_2058_; lean_object* v_tail_2059_; uint8_t v___x_2060_; 
v_head_2058_ = lean_ctor_get(v_x_2056_, 0);
lean_inc(v_head_2058_);
v_tail_2059_ = lean_ctor_get(v_x_2056_, 1);
lean_inc(v_tail_2059_);
lean_dec_ref_known(v_x_2056_, 2);
lean_inc_ref(v_u_2055_);
v___x_2060_ = lp_TensorEngine_TensorEngine_Solver_bndOk(v_u_2055_, v_head_2058_);
if (v___x_2060_ == 0)
{
lean_dec(v_tail_2059_);
lean_dec_ref(v_u_2055_);
return v___x_2060_;
}
else
{
v_x_2056_ = v_tail_2059_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1___boxed(lean_object* v_u_2062_, lean_object* v_x_2063_){
_start:
{
uint8_t v_res_2064_; lean_object* v_r_2065_; 
v_res_2064_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1(v_u_2062_, v_x_2063_);
v_r_2065_ = lean_box(v_res_2064_);
return v_r_2065_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11(lean_object* v___x_2066_, lean_object* v_x_2067_){
_start:
{
if (lean_obj_tag(v_x_2067_) == 0)
{
uint8_t v___x_2068_; 
lean_dec_ref(v___x_2066_);
v___x_2068_ = 1;
return v___x_2068_;
}
else
{
lean_object* v_head_2069_; lean_object* v_tail_2070_; lean_object* v___x_2071_; uint8_t v___x_2072_; 
v_head_2069_ = lean_ctor_get(v_x_2067_, 0);
lean_inc(v_head_2069_);
v_tail_2070_ = lean_ctor_get(v_x_2067_, 1);
lean_inc(v_tail_2070_);
lean_dec_ref_known(v_x_2067_, 2);
lean_inc_ref(v___x_2066_);
v___x_2071_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_2071_, 0, v___x_2066_);
v___x_2072_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_2069_, v___x_2071_);
if (v___x_2072_ == 0)
{
lean_dec(v_tail_2070_);
lean_dec_ref(v___x_2066_);
return v___x_2072_;
}
else
{
v_x_2067_ = v_tail_2070_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11___boxed(lean_object* v___x_2074_, lean_object* v_x_2075_){
_start:
{
uint8_t v_res_2076_; lean_object* v_r_2077_; 
v_res_2076_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11(v___x_2074_, v_x_2075_);
v_r_2077_ = lean_box(v_res_2076_);
return v_r_2077_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3(lean_object* v_u_2078_, lean_object* v_x_2079_){
_start:
{
if (lean_obj_tag(v_x_2079_) == 0)
{
uint8_t v___x_2080_; 
lean_dec_ref(v_u_2078_);
v___x_2080_ = 1;
return v___x_2080_;
}
else
{
lean_object* v_head_2081_; lean_object* v_tail_2082_; lean_object* v_lp_2083_; lean_object* v___x_2084_; uint8_t v___x_2085_; 
v_head_2081_ = lean_ctor_get(v_x_2079_, 0);
v_tail_2082_ = lean_ctor_get(v_x_2079_, 1);
v_lp_2083_ = lean_ctor_get(v_u_2078_, 0);
lean_inc_ref(v_lp_2083_);
v___x_2084_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_lp_2083_);
v___x_2085_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_head_2081_, v___x_2084_);
lean_dec(v___x_2084_);
if (v___x_2085_ == 0)
{
lean_dec_ref(v_u_2078_);
return v___x_2085_;
}
else
{
v_x_2079_ = v_tail_2082_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3___boxed(lean_object* v_u_2087_, lean_object* v_x_2088_){
_start:
{
uint8_t v_res_2089_; lean_object* v_r_2090_; 
v_res_2089_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3(v_u_2087_, v_x_2088_);
lean_dec(v_x_2088_);
v_r_2090_ = lean_box(v_res_2089_);
return v_r_2090_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8(lean_object* v_u_2091_, lean_object* v_x_2092_){
_start:
{
if (lean_obj_tag(v_x_2092_) == 0)
{
uint8_t v___x_2093_; 
lean_dec_ref(v_u_2091_);
v___x_2093_ = 1;
return v___x_2093_;
}
else
{
lean_object* v_head_2094_; lean_object* v_tail_2095_; uint8_t v___x_2096_; 
v_head_2094_ = lean_ctor_get(v_x_2092_, 0);
lean_inc(v_head_2094_);
v_tail_2095_ = lean_ctor_get(v_x_2092_, 1);
lean_inc(v_tail_2095_);
lean_dec_ref_known(v_x_2092_, 2);
lean_inc_ref(v_u_2091_);
v___x_2096_ = lp_TensorEngine_TensorEngine_Solver_gaugeOk(v_u_2091_, v_head_2094_);
if (v___x_2096_ == 0)
{
lean_dec(v_tail_2095_);
lean_dec_ref(v_u_2091_);
return v___x_2096_;
}
else
{
v_x_2092_ = v_tail_2095_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8___boxed(lean_object* v_u_2098_, lean_object* v_x_2099_){
_start:
{
uint8_t v_res_2100_; lean_object* v_r_2101_; 
v_res_2100_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8(v_u_2098_, v_x_2099_);
v_r_2101_ = lean_box(v_res_2100_);
return v_r_2101_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0(lean_object* v_t_2102_, lean_object* v_u_2103_, lean_object* v_x_2104_){
_start:
{
if (lean_obj_tag(v_x_2104_) == 0)
{
uint8_t v___x_2105_; 
lean_dec_ref(v_u_2103_);
lean_dec(v_t_2102_);
v___x_2105_ = 0;
return v___x_2105_;
}
else
{
lean_object* v_head_2106_; lean_object* v_tail_2107_; lean_object* v___x_2109_; uint8_t v_isShared_2110_; uint8_t v_isSharedCheck_2129_; 
v_head_2106_ = lean_ctor_get(v_x_2104_, 0);
v_tail_2107_ = lean_ctor_get(v_x_2104_, 1);
v_isSharedCheck_2129_ = !lean_is_exclusive(v_x_2104_);
if (v_isSharedCheck_2129_ == 0)
{
v___x_2109_ = v_x_2104_;
v_isShared_2110_ = v_isSharedCheck_2129_;
goto v_resetjp_2108_;
}
else
{
lean_inc(v_tail_2107_);
lean_inc(v_head_2106_);
lean_dec(v_x_2104_);
v___x_2109_ = lean_box(0);
v_isShared_2110_ = v_isSharedCheck_2129_;
goto v_resetjp_2108_;
}
v_resetjp_2108_:
{
uint8_t v___y_2112_; lean_object* v_form_2114_; lean_object* v_extra_2115_; lean_object* v___x_2116_; lean_object* v___x_2117_; lean_object* v___x_2118_; lean_object* v___x_2120_; 
v_form_2114_ = lean_ctor_get(v_head_2106_, 0);
lean_inc(v_form_2114_);
v_extra_2115_ = lean_ctor_get(v_head_2106_, 1);
lean_inc(v_extra_2115_);
lean_dec(v_head_2106_);
v___x_2116_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
lean_inc(v_t_2102_);
v___x_2117_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2117_, 0, v_t_2102_);
lean_ctor_set(v___x_2117_, 1, v___x_2116_);
v___x_2118_ = lean_box(0);
if (v_isShared_2110_ == 0)
{
lean_ctor_set(v___x_2109_, 1, v___x_2118_);
lean_ctor_set(v___x_2109_, 0, v___x_2117_);
v___x_2120_ = v___x_2109_;
goto v_reusejp_2119_;
}
else
{
lean_object* v_reuseFailAlloc_2128_; 
v_reuseFailAlloc_2128_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2128_, 0, v___x_2117_);
lean_ctor_set(v_reuseFailAlloc_2128_, 1, v___x_2118_);
v___x_2120_ = v_reuseFailAlloc_2128_;
goto v_reusejp_2119_;
}
v___jp_2111_:
{
if (v___y_2112_ == 0)
{
v_x_2104_ = v_tail_2107_;
goto _start;
}
else
{
lean_dec(v_tail_2107_);
lean_dec_ref(v_u_2103_);
lean_dec(v_t_2102_);
return v___y_2112_;
}
}
v_reusejp_2119_:
{
uint8_t v___x_2121_; 
v___x_2121_ = lp_TensorEngine_List_beq___at___00TensorEngine_Solver_instBEqRow_beq_spec__0(v_form_2114_, v___x_2120_);
lean_dec_ref(v___x_2120_);
lean_dec(v_form_2114_);
if (v___x_2121_ == 0)
{
lean_dec(v_extra_2115_);
v___y_2112_ = v___x_2121_;
goto v___jp_2111_;
}
else
{
uint8_t v___x_2122_; 
v___x_2122_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_extra_2115_, v___x_2118_);
if (v___x_2122_ == 0)
{
lean_object* v_pivots_2123_; lean_object* v___x_2124_; lean_object* v___x_2125_; lean_object* v___x_2126_; uint8_t v___x_2127_; 
v_pivots_2123_ = lean_ctor_get(v_u_2103_, 3);
v___x_2124_ = lp_TensorEngine_List_idxOf___at___00TensorEngine_Solver_pivotsOk_spec__0(v_t_2102_, v_pivots_2123_);
v___x_2125_ = ((lean_object*)(lp_TensorEngine_List_all___at___00TensorEngine_Solver_searchTreeOk_spec__3___closed__0));
lean_inc(v_pivots_2123_);
v___x_2126_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v_pivots_2123_, v_pivots_2123_, v___x_2124_, v___x_2125_);
v___x_2127_ = l_List_beq___at___00Lean_MacroScopesView_equalScope_spec__0(v_extra_2115_, v___x_2126_);
lean_dec(v___x_2126_);
lean_dec(v_extra_2115_);
v___y_2112_ = v___x_2127_;
goto v___jp_2111_;
}
else
{
lean_dec(v_extra_2115_);
v___y_2112_ = v___x_2122_;
goto v___jp_2111_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0___boxed(lean_object* v_t_2130_, lean_object* v_u_2131_, lean_object* v_x_2132_){
_start:
{
uint8_t v_res_2133_; lean_object* v_r_2134_; 
v_res_2133_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0(v_t_2130_, v_u_2131_, v_x_2132_);
v_r_2134_ = lean_box(v_res_2133_);
return v_r_2134_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2(lean_object* v_u_2135_, lean_object* v_x_2136_){
_start:
{
if (lean_obj_tag(v_x_2136_) == 0)
{
uint8_t v___x_2137_; 
lean_dec_ref(v_u_2135_);
v___x_2137_ = 1;
return v___x_2137_;
}
else
{
lean_object* v_head_2138_; lean_object* v_tail_2139_; lean_object* v_bounds_2140_; uint8_t v___x_2141_; 
v_head_2138_ = lean_ctor_get(v_x_2136_, 0);
lean_inc(v_head_2138_);
v_tail_2139_ = lean_ctor_get(v_x_2136_, 1);
lean_inc(v_tail_2139_);
lean_dec_ref_known(v_x_2136_, 2);
v_bounds_2140_ = lean_ctor_get(v_u_2135_, 4);
lean_inc(v_bounds_2140_);
lean_inc_ref(v_u_2135_);
v___x_2141_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_uniqueOk_spec__0(v_head_2138_, v_u_2135_, v_bounds_2140_);
if (v___x_2141_ == 0)
{
lean_dec(v_tail_2139_);
lean_dec_ref(v_u_2135_);
return v___x_2141_;
}
else
{
v_x_2136_ = v_tail_2139_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2___boxed(lean_object* v_u_2143_, lean_object* v_x_2144_){
_start:
{
uint8_t v_res_2145_; lean_object* v_r_2146_; 
v_res_2145_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2(v_u_2143_, v_x_2144_);
v_r_2146_ = lean_box(v_res_2145_);
return v_r_2146_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9(lean_object* v_u_2147_, lean_object* v_x_2148_){
_start:
{
if (lean_obj_tag(v_x_2148_) == 0)
{
uint8_t v___x_2149_; 
lean_dec_ref(v_u_2147_);
v___x_2149_ = 1;
return v___x_2149_;
}
else
{
lean_object* v_head_2150_; lean_object* v_tail_2151_; uint8_t v___x_2152_; 
v_head_2150_ = lean_ctor_get(v_x_2148_, 0);
lean_inc(v_head_2150_);
v_tail_2151_ = lean_ctor_get(v_x_2148_, 1);
lean_inc(v_tail_2151_);
lean_dec_ref_known(v_x_2148_, 2);
lean_inc_ref(v_u_2147_);
v___x_2152_ = lp_TensorEngine_TensorEngine_Solver_tradeoffOk(v_u_2147_, v_head_2150_);
if (v___x_2152_ == 0)
{
lean_dec(v_tail_2151_);
lean_dec_ref(v_u_2147_);
return v___x_2152_;
}
else
{
v_x_2148_ = v_tail_2151_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9___boxed(lean_object* v_u_2154_, lean_object* v_x_2155_){
_start:
{
uint8_t v_res_2156_; lean_object* v_r_2157_; 
v_res_2156_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9(v_u_2154_, v_x_2155_);
v_r_2157_ = lean_box(v_res_2156_);
return v_r_2157_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13(lean_object* v___x_2158_, lean_object* v_x_2159_){
_start:
{
if (lean_obj_tag(v_x_2159_) == 0)
{
uint8_t v___x_2160_; 
lean_dec_ref(v___x_2158_);
v___x_2160_ = 0;
return v___x_2160_;
}
else
{
lean_object* v_head_2161_; lean_object* v_tail_2162_; lean_object* v___x_2163_; uint8_t v___x_2164_; 
v_head_2161_ = lean_ctor_get(v_x_2159_, 0);
lean_inc(v_head_2161_);
v_tail_2162_ = lean_ctor_get(v_x_2159_, 1);
lean_inc(v_tail_2162_);
lean_dec_ref_known(v_x_2159_, 2);
lean_inc_ref(v___x_2158_);
v___x_2163_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Certificate_at___boxed), 2, 1);
lean_closure_set(v___x_2163_, 0, v___x_2158_);
v___x_2164_ = lp_TensorEngine_TensorEngine_Solver_holdsAt(v_head_2161_, v___x_2163_);
if (v___x_2164_ == 0)
{
v_x_2159_ = v_tail_2162_;
goto _start;
}
else
{
lean_dec(v_tail_2162_);
lean_dec_ref(v___x_2158_);
return v___x_2164_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13___boxed(lean_object* v___x_2166_, lean_object* v_x_2167_){
_start:
{
uint8_t v_res_2168_; lean_object* v_r_2169_; 
v_res_2168_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13(v___x_2166_, v_x_2167_);
v_r_2169_ = lean_box(v_res_2168_);
return v_r_2169_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12(lean_object* v___x_2170_, lean_object* v_x_2171_){
_start:
{
if (lean_obj_tag(v_x_2171_) == 0)
{
uint8_t v___x_2172_; 
lean_dec_ref(v___x_2170_);
v___x_2172_ = 1;
return v___x_2172_;
}
else
{
lean_object* v_head_2173_; lean_object* v_tail_2174_; uint8_t v___x_2175_; 
v_head_2173_ = lean_ctor_get(v_x_2171_, 0);
lean_inc(v_head_2173_);
v_tail_2174_ = lean_ctor_get(v_x_2171_, 1);
lean_inc(v_tail_2174_);
lean_dec_ref_known(v_x_2171_, 2);
lean_inc_ref(v___x_2170_);
v___x_2175_ = lp_TensorEngine_List_any___at___00TensorEngine_Solver_disjOk_spec__0___at___00List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12_spec__13(v___x_2170_, v_head_2173_);
if (v___x_2175_ == 0)
{
lean_dec(v_tail_2174_);
lean_dec_ref(v___x_2170_);
return v___x_2175_;
}
else
{
v_x_2171_ = v_tail_2174_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12___boxed(lean_object* v___x_2177_, lean_object* v_x_2178_){
_start:
{
uint8_t v_res_2179_; lean_object* v_r_2180_; 
v_res_2179_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12(v___x_2177_, v_x_2178_);
v_r_2180_ = lean_box(v_res_2179_);
return v_r_2180_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Solver_uniqueOk(lean_object* v_u_2181_){
_start:
{
lean_object* v_lp_2182_; lean_object* v_disjunctions_2183_; lean_object* v_pivots_2184_; lean_object* v_bounds_2185_; lean_object* v_gauge_2186_; lean_object* v_tradeoffs_2187_; lean_object* v_face_2188_; lean_object* v_rows_2189_; lean_object* v_pins_2190_; uint8_t v___y_2192_; uint8_t v___x_2204_; 
v_lp_2182_ = lean_ctor_get(v_u_2181_, 0);
lean_inc_ref_n(v_lp_2182_, 2);
v_disjunctions_2183_ = lean_ctor_get(v_u_2181_, 1);
v_pivots_2184_ = lean_ctor_get(v_u_2181_, 3);
v_bounds_2185_ = lean_ctor_get(v_u_2181_, 4);
v_gauge_2186_ = lean_ctor_get(v_u_2181_, 5);
v_tradeoffs_2187_ = lean_ctor_get(v_u_2181_, 6);
lean_inc(v_tradeoffs_2187_);
v_face_2188_ = lean_ctor_get(v_u_2181_, 7);
lean_inc(v_face_2188_);
v_rows_2189_ = lean_ctor_get(v_lp_2182_, 1);
lean_inc_n(v_rows_2189_, 2);
v_pins_2190_ = lean_ctor_get(v_lp_2182_, 3);
v___x_2204_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__11(v_lp_2182_, v_rows_2189_);
if (v___x_2204_ == 0)
{
v___y_2192_ = v___x_2204_;
goto v___jp_2191_;
}
else
{
uint8_t v___x_2205_; 
lean_inc(v_disjunctions_2183_);
lean_inc_ref(v_lp_2182_);
v___x_2205_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_disjOk_spec__1___at___00TensorEngine_Solver_uniqueOk_spec__12(v_lp_2182_, v_disjunctions_2183_);
v___y_2192_ = v___x_2205_;
goto v___jp_2191_;
}
v___jp_2191_:
{
if (v___y_2192_ == 0)
{
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___y_2192_;
}
else
{
uint8_t v___x_2193_; 
lean_inc_ref(v_u_2181_);
v___x_2193_ = lp_TensorEngine_TensorEngine_Solver_lexOk(v_u_2181_);
if (v___x_2193_ == 0)
{
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2193_;
}
else
{
uint8_t v___x_2194_; 
v___x_2194_ = lp_TensorEngine_TensorEngine_Solver_pivotsOk(v_u_2181_);
if (v___x_2194_ == 0)
{
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2194_;
}
else
{
uint8_t v___x_2195_; 
lean_inc(v_bounds_2185_);
lean_inc_ref(v_u_2181_);
v___x_2195_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__1(v_u_2181_, v_bounds_2185_);
if (v___x_2195_ == 0)
{
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2195_;
}
else
{
lean_object* v___x_2196_; uint8_t v___x_2197_; 
lean_inc_ref(v_lp_2182_);
v___x_2196_ = lp_TensorEngine_TensorEngine_Solver_Certificate_order(v_lp_2182_);
lean_inc(v___x_2196_);
lean_inc_ref(v_u_2181_);
v___x_2197_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__2(v_u_2181_, v___x_2196_);
if (v___x_2197_ == 0)
{
lean_dec(v___x_2196_);
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2197_;
}
else
{
uint8_t v___x_2198_; 
lean_inc_ref(v_u_2181_);
v___x_2198_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__3(v_u_2181_, v_pivots_2184_);
if (v___x_2198_ == 0)
{
lean_dec(v___x_2196_);
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2198_;
}
else
{
uint8_t v___x_2199_; 
lean_inc_ref(v_u_2181_);
lean_inc_n(v_pivots_2184_, 2);
v___x_2199_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__7(v_pivots_2184_, v_u_2181_, v_pivots_2184_);
if (v___x_2199_ == 0)
{
lean_dec(v___x_2196_);
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2199_;
}
else
{
uint8_t v___x_2200_; 
lean_inc(v_gauge_2186_);
lean_inc_ref(v_u_2181_);
v___x_2200_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__8(v_u_2181_, v_gauge_2186_);
if (v___x_2200_ == 0)
{
lean_dec(v___x_2196_);
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec(v_tradeoffs_2187_);
lean_dec_ref(v_lp_2182_);
lean_dec_ref(v_u_2181_);
return v___x_2200_;
}
else
{
uint8_t v___x_2201_; 
v___x_2201_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__9(v_u_2181_, v_tradeoffs_2187_);
if (v___x_2201_ == 0)
{
lean_dec(v___x_2196_);
lean_dec(v_rows_2189_);
lean_dec(v_face_2188_);
lean_dec_ref(v_lp_2182_);
return v___x_2201_;
}
else
{
lean_object* v___x_2202_; uint8_t v___x_2203_; 
lean_inc(v_pins_2190_);
v___x_2202_ = l_List_appendTR___redArg(v_pins_2190_, v___x_2196_);
v___x_2203_ = lp_TensorEngine_List_all___at___00TensorEngine_Solver_uniqueOk_spec__10(v_rows_2189_, v___x_2202_, v_lp_2182_, v_face_2188_);
lean_dec(v___x_2202_);
lean_dec(v_rows_2189_);
return v___x_2203_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_uniqueOk___boxed(lean_object* v_u_2206_){
_start:
{
uint8_t v_res_2207_; lean_object* v_r_2208_; 
v_res_2207_ = lp_TensorEngine_TensorEngine_Solver_uniqueOk(v_u_2206_);
v_r_2208_ = lean_box(v_res_2207_);
return v_r_2208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg(lean_object* v_x_2209_, lean_object* v_x_2210_){
_start:
{
if (lean_obj_tag(v_x_2210_) == 0)
{
lean_object* v___x_2211_; 
v___x_2211_ = lean_box(0);
return v___x_2211_;
}
else
{
lean_object* v_head_2212_; lean_object* v_tail_2213_; lean_object* v_fst_2214_; lean_object* v_snd_2215_; uint8_t v___x_2216_; 
v_head_2212_ = lean_ctor_get(v_x_2210_, 0);
v_tail_2213_ = lean_ctor_get(v_x_2210_, 1);
v_fst_2214_ = lean_ctor_get(v_head_2212_, 0);
v_snd_2215_ = lean_ctor_get(v_head_2212_, 1);
v___x_2216_ = lean_nat_dec_eq(v_x_2209_, v_fst_2214_);
if (v___x_2216_ == 0)
{
v_x_2210_ = v_tail_2213_;
goto _start;
}
else
{
lean_object* v___x_2218_; 
lean_inc(v_snd_2215_);
v___x_2218_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2218_, 0, v_snd_2215_);
return v___x_2218_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg___boxed(lean_object* v_x_2219_, lean_object* v_x_2220_){
_start:
{
lean_object* v_res_2221_; 
v_res_2221_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg(v_x_2219_, v_x_2220_);
lean_dec(v_x_2220_);
lean_dec(v_x_2219_);
return v_res_2221_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1(lean_object* v_entries_2222_, lean_object* v_a_2223_, lean_object* v_a_2224_){
_start:
{
if (lean_obj_tag(v_a_2223_) == 0)
{
lean_object* v___x_2225_; 
v___x_2225_ = l_List_reverse___redArg(v_a_2224_);
return v___x_2225_;
}
else
{
lean_object* v_head_2226_; lean_object* v_tail_2227_; lean_object* v___x_2229_; uint8_t v_isShared_2230_; uint8_t v_isSharedCheck_2240_; 
v_head_2226_ = lean_ctor_get(v_a_2223_, 0);
v_tail_2227_ = lean_ctor_get(v_a_2223_, 1);
v_isSharedCheck_2240_ = !lean_is_exclusive(v_a_2223_);
if (v_isSharedCheck_2240_ == 0)
{
v___x_2229_ = v_a_2223_;
v_isShared_2230_ = v_isSharedCheck_2240_;
goto v_resetjp_2228_;
}
else
{
lean_inc(v_tail_2227_);
lean_inc(v_head_2226_);
lean_dec(v_a_2223_);
v___x_2229_ = lean_box(0);
v_isShared_2230_ = v_isSharedCheck_2240_;
goto v_resetjp_2228_;
}
v_resetjp_2228_:
{
lean_object* v___y_2232_; lean_object* v___x_2237_; 
v___x_2237_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg(v_head_2226_, v_entries_2222_);
lean_dec(v_head_2226_);
if (lean_obj_tag(v___x_2237_) == 0)
{
lean_object* v___x_2238_; 
v___x_2238_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___y_2232_ = v___x_2238_;
goto v___jp_2231_;
}
else
{
lean_object* v_val_2239_; 
v_val_2239_ = lean_ctor_get(v___x_2237_, 0);
lean_inc(v_val_2239_);
lean_dec_ref_known(v___x_2237_, 1);
v___y_2232_ = v_val_2239_;
goto v___jp_2231_;
}
v___jp_2231_:
{
lean_object* v___x_2234_; 
if (v_isShared_2230_ == 0)
{
lean_ctor_set(v___x_2229_, 1, v_a_2224_);
lean_ctor_set(v___x_2229_, 0, v___y_2232_);
v___x_2234_ = v___x_2229_;
goto v_reusejp_2233_;
}
else
{
lean_object* v_reuseFailAlloc_2236_; 
v_reuseFailAlloc_2236_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2236_, 0, v___y_2232_);
lean_ctor_set(v_reuseFailAlloc_2236_, 1, v_a_2224_);
v___x_2234_ = v_reuseFailAlloc_2236_;
goto v_reusejp_2233_;
}
v_reusejp_2233_:
{
v_a_2223_ = v_tail_2227_;
v_a_2224_ = v___x_2234_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1___boxed(lean_object* v_entries_2241_, lean_object* v_a_2242_, lean_object* v_a_2243_){
_start:
{
lean_object* v_res_2244_; 
v_res_2244_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1(v_entries_2241_, v_a_2242_, v_a_2243_);
lean_dec(v_entries_2241_);
return v_res_2244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dense(lean_object* v_n_2245_, lean_object* v_entries_2246_){
_start:
{
lean_object* v___x_2247_; lean_object* v___x_2248_; lean_object* v___x_2249_; 
v___x_2247_ = l_List_range(v_n_2245_);
v___x_2248_ = lean_box(0);
v___x_2249_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Solver_dense_spec__1(v_entries_2246_, v___x_2247_, v___x_2248_);
return v___x_2249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dense___boxed(lean_object* v_n_2250_, lean_object* v_entries_2251_){
_start:
{
lean_object* v_res_2252_; 
v_res_2252_ = lp_TensorEngine_TensorEngine_Solver_dense(v_n_2250_, v_entries_2251_);
lean_dec(v_entries_2251_);
return v_res_2252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0(lean_object* v_00_u03b2_2253_, lean_object* v_x_2254_, lean_object* v_x_2255_){
_start:
{
lean_object* v___x_2256_; 
v___x_2256_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___redArg(v_x_2254_, v_x_2255_);
return v___x_2256_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0___boxed(lean_object* v_00_u03b2_2257_, lean_object* v_x_2258_, lean_object* v_x_2259_){
_start:
{
lean_object* v_res_2260_; 
v_res_2260_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Solver_dense_spec__0(v_00_u03b2_2257_, v_x_2258_, v_x_2259_);
lean_dec(v_x_2259_);
lean_dec(v_x_2258_);
return v_res_2260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dirR(lean_object* v_g_2261_, lean_object* v_j_2262_){
_start:
{
lean_object* v_dir_2263_; lean_object* v___x_2264_; lean_object* v___f_2265_; 
v_dir_2263_ = lean_ctor_get(v_g_2261_, 1);
v___x_2264_ = lp_TensorEngine_TensorEngine_Solver_pointAt(v_dir_2263_, v_j_2262_);
v___f_2265_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_2265_, 0, v___x_2264_);
return v___f_2265_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_dirR___boxed(lean_object* v_g_2266_, lean_object* v_j_2267_){
_start:
{
lean_object* v_res_2268_; 
v_res_2268_ = lp_TensorEngine_TensorEngine_Solver_dirR(v_g_2266_, v_j_2267_);
lean_dec_ref(v_g_2266_);
return v_res_2268_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_orbitFrom(lean_object* v_x_2269_, lean_object* v_x_2270_, lean_object* v_x_2271_){
_start:
{
if (lean_obj_tag(v_x_2270_) == 0)
{
lean_object* v___x_2272_; 
v___x_2272_ = lean_apply_1(v_x_2269_, v_x_2271_);
return v___x_2272_;
}
else
{
lean_object* v_head_2273_; lean_object* v_tail_2274_; lean_object* v_fst_2275_; lean_object* v_snd_2276_; lean_object* v___x_2277_; lean_object* v___x_2278_; lean_object* v___f_2279_; lean_object* v___f_2280_; 
v_head_2273_ = lean_ctor_get(v_x_2270_, 0);
lean_inc(v_head_2273_);
v_tail_2274_ = lean_ctor_get(v_x_2270_, 1);
lean_inc(v_tail_2274_);
lean_dec_ref_known(v_x_2270_, 2);
v_fst_2275_ = lean_ctor_get(v_head_2273_, 0);
lean_inc(v_fst_2275_);
v_snd_2276_ = lean_ctor_get(v_head_2273_, 1);
lean_inc(v_snd_2276_);
lean_dec(v_head_2273_);
lean_inc(v_x_2271_);
v___x_2277_ = lp_TensorEngine_TensorEngine_Solver_orbitFrom(v_x_2269_, v_tail_2274_, v_x_2271_);
v___x_2278_ = lp_TensorEngine_TensorEngine_Solver_dirR(v_snd_2276_, v_x_2271_);
lean_dec(v_snd_2276_);
v___f_2279_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_2279_, 0, v_fst_2275_);
lean_closure_set(v___f_2279_, 1, v___x_2278_);
v___f_2280_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_2280_, 0, v___x_2277_);
lean_closure_set(v___f_2280_, 1, v___f_2279_);
return v___f_2280_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0(lean_object* v_lp_2281_, lean_object* v_i_2282_){
_start:
{
lean_object* v___x_2283_; lean_object* v___f_2284_; 
v___x_2283_ = lp_TensorEngine_TensorEngine_Solver_Certificate_at(v_lp_2281_, v_i_2282_);
v___f_2284_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_2284_, 0, v___x_2283_);
return v___f_2284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0___boxed(lean_object* v_lp_2285_, lean_object* v_i_2286_){
_start:
{
lean_object* v_res_2287_; 
v_res_2287_ = lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0(v_lp_2285_, v_i_2286_);
lean_dec_ref(v_lp_2285_);
return v_res_2287_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit(lean_object* v_u_2288_, lean_object* v_cs_2289_, lean_object* v_j_2290_){
_start:
{
lean_object* v_lp_2291_; lean_object* v_gauge_2292_; lean_object* v___f_2293_; lean_object* v___x_2294_; lean_object* v___x_2295_; 
v_lp_2291_ = lean_ctor_get(v_u_2288_, 0);
lean_inc_ref(v_lp_2291_);
v_gauge_2292_ = lean_ctor_get(v_u_2288_, 5);
lean_inc(v_gauge_2292_);
lean_dec_ref(v_u_2288_);
v___f_2293_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Solver_Uniqueness_orbit___lam__0___boxed), 2, 1);
lean_closure_set(v___f_2293_, 0, v_lp_2291_);
v___x_2294_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v_cs_2289_, v_gauge_2292_);
v___x_2295_ = lp_TensorEngine_TensorEngine_Solver_orbitFrom(v___f_2293_, v___x_2294_, v_j_2290_);
return v___x_2295_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4(void){
_start:
{
lean_object* v___x_2304_; lean_object* v___x_2305_; lean_object* v___x_2306_; 
v___x_2304_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2305_ = lean_unsigned_to_nat(0u);
v___x_2306_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2306_, 0, v___x_2305_);
lean_ctor_set(v___x_2306_, 1, v___x_2304_);
return v___x_2306_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5(void){
_start:
{
lean_object* v___x_2307_; lean_object* v___x_2308_; lean_object* v___x_2309_; 
v___x_2307_ = lean_box(0);
v___x_2308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2309_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2309_, 0, v___x_2308_);
lean_ctor_set(v___x_2309_, 1, v___x_2307_);
return v___x_2309_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6(void){
_start:
{
lean_object* v___x_2310_; lean_object* v___x_2311_; lean_object* v___x_2312_; 
v___x_2310_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2311_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5);
v___x_2312_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2312_, 0, v___x_2311_);
lean_ctor_set(v___x_2312_, 1, v___x_2310_);
return v___x_2312_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7(void){
_start:
{
lean_object* v___x_2313_; lean_object* v___x_2314_; lean_object* v___x_2315_; 
v___x_2313_ = lean_box(0);
v___x_2314_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6);
v___x_2315_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2315_, 0, v___x_2314_);
lean_ctor_set(v___x_2315_, 1, v___x_2313_);
return v___x_2315_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8(void){
_start:
{
lean_object* v___x_2316_; lean_object* v___x_2317_; lean_object* v___x_2318_; 
v___x_2316_ = lean_box(0);
v___x_2317_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2318_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2318_, 0, v___x_2317_);
lean_ctor_set(v___x_2318_, 1, v___x_2316_);
return v___x_2318_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9(void){
_start:
{
lean_object* v___x_2319_; lean_object* v___x_2320_; lean_object* v___x_2321_; 
v___x_2319_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8);
v___x_2320_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2321_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2321_, 0, v___x_2320_);
lean_ctor_set(v___x_2321_, 1, v___x_2319_);
return v___x_2321_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10(void){
_start:
{
lean_object* v___x_2322_; lean_object* v___x_2323_; lean_object* v___x_2324_; lean_object* v___x_2325_; lean_object* v___x_2326_; lean_object* v___x_2327_; 
v___x_2322_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9);
v___x_2323_ = lean_box(0);
v___x_2324_ = lean_unsigned_to_nat(1u);
v___x_2325_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__7);
v___x_2326_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__3));
v___x_2327_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2327_, 0, v___x_2326_);
lean_ctor_set(v___x_2327_, 1, v___x_2325_);
lean_ctor_set(v___x_2327_, 2, v___x_2324_);
lean_ctor_set(v___x_2327_, 3, v___x_2323_);
lean_ctor_set(v___x_2327_, 4, v___x_2322_);
lean_ctor_set(v___x_2327_, 5, v___x_2323_);
lean_ctor_set(v___x_2327_, 6, v___x_2323_);
lean_ctor_set(v___x_2327_, 7, v___x_2323_);
lean_ctor_set(v___x_2327_, 8, v___x_2323_);
return v___x_2327_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp(void){
_start:
{
lean_object* v___x_2328_; 
v___x_2328_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__10);
return v___x_2328_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0(void){
_start:
{
lean_object* v___x_2329_; lean_object* v___x_2330_; lean_object* v___x_2331_; 
v___x_2329_ = lean_box(0);
v___x_2330_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2331_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2331_, 0, v___x_2330_);
lean_ctor_set(v___x_2331_, 1, v___x_2329_);
return v___x_2331_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1(void){
_start:
{
lean_object* v___x_2332_; lean_object* v___x_2333_; lean_object* v___x_2334_; 
v___x_2332_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2333_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2334_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2334_, 0, v___x_2333_);
lean_ctor_set(v___x_2334_, 1, v___x_2332_);
return v___x_2334_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2(void){
_start:
{
lean_object* v___x_2335_; lean_object* v___x_2336_; lean_object* v___x_2337_; 
v___x_2335_ = lean_box(0);
v___x_2336_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1);
v___x_2337_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2337_, 0, v___x_2336_);
lean_ctor_set(v___x_2337_, 1, v___x_2335_);
return v___x_2337_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows(void){
_start:
{
lean_object* v___x_2338_; 
v___x_2338_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2);
return v___x_2338_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0(void){
_start:
{
lean_object* v___x_2339_; lean_object* v___x_2340_; lean_object* v___x_2341_; 
v___x_2339_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__2);
v___x_2340_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1);
v___x_2341_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2341_, 0, v___x_2340_);
lean_ctor_set(v___x_2341_, 1, v___x_2339_);
return v___x_2341_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1(void){
_start:
{
lean_object* v___x_2342_; lean_object* v___x_2343_; lean_object* v___x_2344_; 
v___x_2342_ = lean_box(0);
v___x_2343_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__0);
v___x_2344_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2344_, 0, v___x_2343_);
lean_ctor_set(v___x_2344_, 1, v___x_2342_);
return v___x_2344_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3(void){
_start:
{
lean_object* v___x_2348_; lean_object* v___x_2349_; lean_object* v___x_2350_; 
v___x_2348_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2349_ = lean_unsigned_to_nat(0u);
v___x_2350_ = lean_alloc_ctor(2, 3, 0);
lean_ctor_set(v___x_2350_, 0, v___x_2349_);
lean_ctor_set(v___x_2350_, 1, v___x_2349_);
lean_ctor_set(v___x_2350_, 2, v___x_2348_);
return v___x_2350_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4(void){
_start:
{
lean_object* v___x_2351_; lean_object* v___x_2352_; lean_object* v___x_2353_; 
v___x_2351_ = lean_box(0);
v___x_2352_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__3);
v___x_2353_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2353_, 0, v___x_2352_);
lean_ctor_set(v___x_2353_, 1, v___x_2351_);
return v___x_2353_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5(void){
_start:
{
lean_object* v___x_2354_; lean_object* v___x_2355_; lean_object* v___x_2356_; 
v___x_2354_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__4);
v___x_2355_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__2));
v___x_2356_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2356_, 0, v___x_2355_);
lean_ctor_set(v___x_2356_, 1, v___x_2354_);
return v___x_2356_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6(void){
_start:
{
lean_object* v___x_2357_; lean_object* v___x_2358_; lean_object* v___x_2359_; lean_object* v___x_2360_; 
v___x_2357_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__5);
v___x_2358_ = lean_box(0);
v___x_2359_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__1);
v___x_2360_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2360_, 0, v___x_2359_);
lean_ctor_set(v___x_2360_, 1, v___x_2358_);
lean_ctor_set(v___x_2360_, 2, v___x_2357_);
return v___x_2360_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace(void){
_start:
{
lean_object* v___x_2361_; 
v___x_2361_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace___closed__6);
return v___x_2361_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0(void){
_start:
{
lean_object* v___x_2362_; lean_object* v___x_2363_; lean_object* v___x_2364_; 
v___x_2362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2363_ = lean_unsigned_to_nat(1u);
v___x_2364_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2364_, 0, v___x_2363_);
lean_ctor_set(v___x_2364_, 1, v___x_2362_);
return v___x_2364_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1(void){
_start:
{
lean_object* v___x_2365_; lean_object* v___x_2366_; lean_object* v___x_2367_; 
v___x_2365_ = lean_box(0);
v___x_2366_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0);
v___x_2367_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2367_, 0, v___x_2366_);
lean_ctor_set(v___x_2367_, 1, v___x_2365_);
return v___x_2367_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2(void){
_start:
{
lean_object* v___x_2368_; lean_object* v___x_2369_; lean_object* v___x_2370_; 
v___x_2368_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2370_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2370_, 0, v___x_2369_);
lean_ctor_set(v___x_2370_, 1, v___x_2368_);
return v___x_2370_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3(void){
_start:
{
lean_object* v___x_2371_; lean_object* v___x_2372_; lean_object* v___x_2373_; 
v___x_2371_ = lean_box(0);
v___x_2372_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__2);
v___x_2373_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2373_, 0, v___x_2372_);
lean_ctor_set(v___x_2373_, 1, v___x_2371_);
return v___x_2373_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4(void){
_start:
{
lean_object* v___x_2374_; lean_object* v___x_2375_; lean_object* v___x_2376_; 
v___x_2374_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3);
v___x_2375_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__1);
v___x_2376_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2376_, 0, v___x_2375_);
lean_ctor_set(v___x_2376_, 1, v___x_2374_);
return v___x_2376_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5(void){
_start:
{
lean_object* v___x_2377_; lean_object* v___x_2378_; lean_object* v___x_2379_; 
v___x_2377_ = lean_box(0);
v___x_2378_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__4);
v___x_2379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2379_, 0, v___x_2378_);
lean_ctor_set(v___x_2379_, 1, v___x_2377_);
return v___x_2379_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6(void){
_start:
{
lean_object* v___x_2380_; lean_object* v___x_2381_; lean_object* v___x_2382_; 
v___x_2380_ = lean_box(0);
v___x_2381_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3);
v___x_2382_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2382_, 0, v___x_2381_);
lean_ctor_set(v___x_2382_, 1, v___x_2380_);
return v___x_2382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7(void){
_start:
{
lean_object* v___x_2383_; lean_object* v___x_2384_; lean_object* v___x_2385_; lean_object* v___x_2386_; 
v___x_2383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2384_ = lean_unsigned_to_nat(1u);
v___x_2385_ = lean_unsigned_to_nat(0u);
v___x_2386_ = lean_alloc_ctor(1, 4, 0);
lean_ctor_set(v___x_2386_, 0, v___x_2385_);
lean_ctor_set(v___x_2386_, 1, v___x_2385_);
lean_ctor_set(v___x_2386_, 2, v___x_2384_);
lean_ctor_set(v___x_2386_, 3, v___x_2383_);
return v___x_2386_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8(void){
_start:
{
lean_object* v___x_2387_; lean_object* v___x_2388_; lean_object* v___x_2389_; 
v___x_2387_ = lean_box(0);
v___x_2388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__7);
v___x_2389_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2389_, 0, v___x_2388_);
lean_ctor_set(v___x_2389_, 1, v___x_2387_);
return v___x_2389_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9(void){
_start:
{
lean_object* v___x_2390_; lean_object* v___x_2391_; lean_object* v___x_2392_; lean_object* v___x_2393_; 
v___x_2390_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__8);
v___x_2391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6);
v___x_2392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__5);
v___x_2393_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2393_, 0, v___x_2392_);
lean_ctor_set(v___x_2393_, 1, v___x_2391_);
lean_ctor_set(v___x_2393_, 2, v___x_2390_);
return v___x_2393_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace(void){
_start:
{
lean_object* v___x_2394_; 
v___x_2394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__9);
return v___x_2394_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0(void){
_start:
{
lean_object* v___x_2395_; lean_object* v___x_2396_; lean_object* v___x_2397_; 
v___x_2395_ = lean_box(0);
v___x_2396_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2397_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2397_, 0, v___x_2396_);
lean_ctor_set(v___x_2397_, 1, v___x_2395_);
return v___x_2397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1(void){
_start:
{
lean_object* v___x_2398_; lean_object* v___x_2399_; lean_object* v___x_2400_; 
v___x_2398_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2399_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__0);
v___x_2400_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2400_, 0, v___x_2399_);
lean_ctor_set(v___x_2400_, 1, v___x_2398_);
return v___x_2400_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2(void){
_start:
{
lean_object* v___x_2401_; lean_object* v___x_2402_; lean_object* v___x_2403_; 
v___x_2401_ = lean_box(0);
v___x_2402_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0);
v___x_2403_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2403_, 0, v___x_2402_);
lean_ctor_set(v___x_2403_, 1, v___x_2401_);
return v___x_2403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3(void){
_start:
{
lean_object* v___x_2404_; lean_object* v___x_2405_; lean_object* v___x_2406_; 
v___x_2404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2405_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__2);
v___x_2406_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2406_, 0, v___x_2405_);
lean_ctor_set(v___x_2406_, 1, v___x_2404_);
return v___x_2406_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4(void){
_start:
{
lean_object* v___x_2407_; lean_object* v___x_2408_; lean_object* v___x_2409_; 
v___x_2407_ = lean_box(0);
v___x_2408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__3);
v___x_2409_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2409_, 0, v___x_2408_);
lean_ctor_set(v___x_2409_, 1, v___x_2407_);
return v___x_2409_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5(void){
_start:
{
lean_object* v___x_2410_; lean_object* v___x_2411_; lean_object* v___x_2412_; 
v___x_2410_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__4);
v___x_2411_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__1);
v___x_2412_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2412_, 0, v___x_2411_);
lean_ctor_set(v___x_2412_, 1, v___x_2410_);
return v___x_2412_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp(void){
_start:
{
lean_object* v___x_2413_; lean_object* v_names_2414_; lean_object* v_point_2415_; lean_object* v___x_2416_; lean_object* v___x_2417_; lean_object* v___x_2418_; lean_object* v___x_2419_; 
v___x_2413_ = lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp;
v_names_2414_ = lean_ctor_get(v___x_2413_, 0);
v_point_2415_ = lean_ctor_get(v___x_2413_, 4);
v___x_2416_ = lean_box(0);
v___x_2417_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp___closed__5);
v___x_2418_ = lean_unsigned_to_nat(2u);
lean_inc(v_point_2415_);
lean_inc(v_names_2414_);
v___x_2419_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2419_, 0, v_names_2414_);
lean_ctor_set(v___x_2419_, 1, v___x_2417_);
lean_ctor_set(v___x_2419_, 2, v___x_2418_);
lean_ctor_set(v___x_2419_, 3, v___x_2416_);
lean_ctor_set(v___x_2419_, 4, v_point_2415_);
lean_ctor_set(v___x_2419_, 5, v___x_2416_);
lean_ctor_set(v___x_2419_, 6, v___x_2416_);
lean_ctor_set(v___x_2419_, 7, v___x_2416_);
lean_ctor_set(v___x_2419_, 8, v___x_2416_);
return v___x_2419_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0(void){
_start:
{
lean_object* v___x_2420_; lean_object* v___x_2421_; lean_object* v___x_2422_; 
v___x_2420_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2421_ = lean_unsigned_to_nat(0u);
v___x_2422_ = lean_alloc_ctor(2, 3, 0);
lean_ctor_set(v___x_2422_, 0, v___x_2421_);
lean_ctor_set(v___x_2422_, 1, v___x_2421_);
lean_ctor_set(v___x_2422_, 2, v___x_2420_);
return v___x_2422_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1(void){
_start:
{
lean_object* v___x_2423_; lean_object* v___x_2424_; lean_object* v___x_2425_; 
v___x_2423_ = lean_box(0);
v___x_2424_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__0);
v___x_2425_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2425_, 0, v___x_2424_);
lean_ctor_set(v___x_2425_, 1, v___x_2423_);
return v___x_2425_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2(void){
_start:
{
lean_object* v___x_2426_; lean_object* v___x_2427_; lean_object* v___x_2428_; lean_object* v___x_2429_; 
v___x_2426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__1);
v___x_2427_ = lean_box(0);
v___x_2428_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__6);
v___x_2429_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2429_, 0, v___x_2428_);
lean_ctor_set(v___x_2429_, 1, v___x_2427_);
lean_ctor_set(v___x_2429_, 2, v___x_2426_);
return v___x_2429_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace(void){
_start:
{
lean_object* v___x_2430_; 
v___x_2430_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace___closed__2);
return v___x_2430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4(void){
_start:
{
lean_object* v___x_2439_; lean_object* v___x_2440_; lean_object* v___x_2441_; 
v___x_2439_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2440_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5);
v___x_2441_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2441_, 0, v___x_2440_);
lean_ctor_set(v___x_2441_, 1, v___x_2439_);
return v___x_2441_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5(void){
_start:
{
lean_object* v___x_2442_; lean_object* v___x_2443_; lean_object* v___x_2444_; 
v___x_2442_ = lean_box(0);
v___x_2443_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0);
v___x_2444_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2444_, 0, v___x_2443_);
lean_ctor_set(v___x_2444_, 1, v___x_2442_);
return v___x_2444_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6(void){
_start:
{
lean_object* v___x_2445_; lean_object* v___x_2446_; lean_object* v___x_2447_; 
v___x_2445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5);
v___x_2446_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2447_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2447_, 0, v___x_2446_);
lean_ctor_set(v___x_2447_, 1, v___x_2445_);
return v___x_2447_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7(void){
_start:
{
lean_object* v___x_2448_; lean_object* v___x_2449_; 
v___x_2448_ = lean_unsigned_to_nat(2u);
v___x_2449_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_2448_);
return v___x_2449_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8(void){
_start:
{
lean_object* v___x_2450_; lean_object* v___x_2451_; lean_object* v___x_2452_; 
v___x_2450_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7);
v___x_2451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6);
v___x_2452_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2452_, 0, v___x_2451_);
lean_ctor_set(v___x_2452_, 1, v___x_2450_);
return v___x_2452_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9(void){
_start:
{
lean_object* v___x_2453_; lean_object* v___x_2454_; lean_object* v___x_2455_; 
v___x_2453_ = lean_box(0);
v___x_2454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__8);
v___x_2455_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2455_, 0, v___x_2454_);
lean_ctor_set(v___x_2455_, 1, v___x_2453_);
return v___x_2455_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10(void){
_start:
{
lean_object* v___x_2456_; lean_object* v___x_2457_; lean_object* v___x_2458_; 
v___x_2456_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__9);
v___x_2457_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__4);
v___x_2458_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2458_, 0, v___x_2457_);
lean_ctor_set(v___x_2458_, 1, v___x_2456_);
return v___x_2458_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11(void){
_start:
{
lean_object* v___x_2459_; lean_object* v___x_2460_; lean_object* v___x_2461_; 
v___x_2459_ = lean_box(0);
v___x_2460_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2461_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2461_, 0, v___x_2460_);
lean_ctor_set(v___x_2461_, 1, v___x_2459_);
return v___x_2461_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12(void){
_start:
{
lean_object* v___x_2462_; lean_object* v___x_2463_; lean_object* v___x_2464_; 
v___x_2462_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__11);
v___x_2463_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2464_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2464_, 0, v___x_2463_);
lean_ctor_set(v___x_2464_, 1, v___x_2462_);
return v___x_2464_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13(void){
_start:
{
lean_object* v___x_2465_; lean_object* v___x_2466_; lean_object* v___x_2467_; 
v___x_2465_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5);
v___x_2466_ = lean_unsigned_to_nat(0u);
v___x_2467_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2467_, 0, v___x_2466_);
lean_ctor_set(v___x_2467_, 1, v___x_2465_);
return v___x_2467_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14(void){
_start:
{
lean_object* v___x_2468_; lean_object* v___x_2469_; lean_object* v___x_2470_; 
v___x_2468_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5);
v___x_2469_ = lean_unsigned_to_nat(1u);
v___x_2470_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2470_, 0, v___x_2469_);
lean_ctor_set(v___x_2470_, 1, v___x_2468_);
return v___x_2470_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15(void){
_start:
{
lean_object* v___x_2471_; lean_object* v___x_2472_; lean_object* v___x_2473_; 
v___x_2471_ = lean_box(0);
v___x_2472_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__14);
v___x_2473_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2473_, 0, v___x_2472_);
lean_ctor_set(v___x_2473_, 1, v___x_2471_);
return v___x_2473_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16(void){
_start:
{
lean_object* v___x_2474_; lean_object* v___x_2475_; lean_object* v___x_2476_; 
v___x_2474_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__15);
v___x_2475_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__13);
v___x_2476_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2476_, 0, v___x_2475_);
lean_ctor_set(v___x_2476_, 1, v___x_2474_);
return v___x_2476_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17(void){
_start:
{
lean_object* v___x_2477_; lean_object* v___x_2478_; lean_object* v___x_2479_; lean_object* v___x_2480_; lean_object* v___x_2481_; lean_object* v___x_2482_; lean_object* v___x_2483_; 
v___x_2477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16);
v___x_2478_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__12);
v___x_2479_ = lean_box(0);
v___x_2480_ = lean_unsigned_to_nat(2u);
v___x_2481_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10);
v___x_2482_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3));
v___x_2483_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2483_, 0, v___x_2482_);
lean_ctor_set(v___x_2483_, 1, v___x_2481_);
lean_ctor_set(v___x_2483_, 2, v___x_2480_);
lean_ctor_set(v___x_2483_, 3, v___x_2479_);
lean_ctor_set(v___x_2483_, 4, v___x_2478_);
lean_ctor_set(v___x_2483_, 5, v___x_2477_);
lean_ctor_set(v___x_2483_, 6, v___x_2479_);
lean_ctor_set(v___x_2483_, 7, v___x_2479_);
lean_ctor_set(v___x_2483_, 8, v___x_2479_);
return v___x_2483_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp(void){
_start:
{
lean_object* v___x_2484_; 
v___x_2484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__17);
return v___x_2484_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0(void){
_start:
{
lean_object* v___x_2485_; lean_object* v___x_2486_; lean_object* v___x_2487_; 
v___x_2485_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2486_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__6);
v___x_2487_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2487_, 0, v___x_2486_);
lean_ctor_set(v___x_2487_, 1, v___x_2485_);
return v___x_2487_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1(void){
_start:
{
lean_object* v___x_2488_; lean_object* v___x_2489_; lean_object* v___x_2490_; 
v___x_2488_ = lean_box(0);
v___x_2489_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__0);
v___x_2490_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2490_, 0, v___x_2489_);
lean_ctor_set(v___x_2490_, 1, v___x_2488_);
return v___x_2490_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2(void){
_start:
{
lean_object* v___x_2491_; lean_object* v___x_2492_; lean_object* v___x_2493_; 
v___x_2491_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__1);
v___x_2492_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6);
v___x_2493_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2493_, 0, v___x_2492_);
lean_ctor_set(v___x_2493_, 1, v___x_2491_);
return v___x_2493_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3(void){
_start:
{
lean_object* v___x_2494_; lean_object* v___x_2495_; lean_object* v___x_2496_; lean_object* v___x_2497_; lean_object* v___x_2498_; lean_object* v___x_2499_; lean_object* v___x_2500_; 
v___x_2494_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__16);
v___x_2495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__9);
v___x_2496_ = lean_box(0);
v___x_2497_ = lean_unsigned_to_nat(2u);
v___x_2498_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__2);
v___x_2499_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3));
v___x_2500_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2500_, 0, v___x_2499_);
lean_ctor_set(v___x_2500_, 1, v___x_2498_);
lean_ctor_set(v___x_2500_, 2, v___x_2497_);
lean_ctor_set(v___x_2500_, 3, v___x_2496_);
lean_ctor_set(v___x_2500_, 4, v___x_2495_);
lean_ctor_set(v___x_2500_, 5, v___x_2494_);
lean_ctor_set(v___x_2500_, 6, v___x_2496_);
lean_ctor_set(v___x_2500_, 7, v___x_2496_);
lean_ctor_set(v___x_2500_, 8, v___x_2496_);
return v___x_2500_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain(void){
_start:
{
lean_object* v___x_2501_; 
v___x_2501_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain___closed__3);
return v___x_2501_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0(void){
_start:
{
lean_object* v___x_2502_; lean_object* v___x_2503_; lean_object* v___x_2504_; 
v___x_2502_ = lean_box(0);
v___x_2503_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2504_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2504_, 0, v___x_2503_);
lean_ctor_set(v___x_2504_, 1, v___x_2502_);
return v___x_2504_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1(void){
_start:
{
lean_object* v___x_2505_; lean_object* v___x_2506_; 
v___x_2505_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0);
v___x_2506_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2506_, 0, v___x_2505_);
return v___x_2506_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2(void){
_start:
{
lean_object* v___x_2507_; lean_object* v___x_2508_; lean_object* v___x_2509_; lean_object* v___x_2510_; 
v___x_2507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__1);
v___x_2508_ = lean_box(0);
v___x_2509_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__0);
v___x_2510_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2510_, 0, v___x_2509_);
lean_ctor_set(v___x_2510_, 1, v___x_2508_);
lean_ctor_set(v___x_2510_, 2, v___x_2507_);
return v___x_2510_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3(void){
_start:
{
lean_object* v___x_2511_; lean_object* v___x_2512_; lean_object* v___x_2513_; 
v___x_2511_ = lean_box(0);
v___x_2512_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0);
v___x_2513_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2513_, 0, v___x_2512_);
lean_ctor_set(v___x_2513_, 1, v___x_2511_);
return v___x_2513_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5(void){
_start:
{
lean_object* v___x_2517_; lean_object* v___x_2518_; 
v___x_2517_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3);
v___x_2518_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2518_, 0, v___x_2517_);
return v___x_2518_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6(void){
_start:
{
lean_object* v___x_2519_; lean_object* v___x_2520_; lean_object* v___x_2521_; lean_object* v___x_2522_; 
v___x_2519_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__5);
v___x_2520_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__4));
v___x_2521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3);
v___x_2522_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2522_, 0, v___x_2521_);
lean_ctor_set(v___x_2522_, 1, v___x_2520_);
lean_ctor_set(v___x_2522_, 2, v___x_2519_);
return v___x_2522_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7(void){
_start:
{
lean_object* v___x_2523_; lean_object* v___x_2524_; lean_object* v___x_2525_; 
v___x_2523_ = lean_box(0);
v___x_2524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__6);
v___x_2525_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2525_, 0, v___x_2524_);
lean_ctor_set(v___x_2525_, 1, v___x_2523_);
return v___x_2525_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8(void){
_start:
{
lean_object* v___x_2526_; lean_object* v___x_2527_; lean_object* v___x_2528_; 
v___x_2526_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__7);
v___x_2527_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__2);
v___x_2528_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2528_, 0, v___x_2527_);
lean_ctor_set(v___x_2528_, 1, v___x_2526_);
return v___x_2528_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9(void){
_start:
{
lean_object* v___x_2529_; lean_object* v___x_2530_; lean_object* v___x_2531_; 
v___x_2529_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1);
v___x_2530_ = lean_unsigned_to_nat(0u);
v___x_2531_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2531_, 0, v___x_2530_);
lean_ctor_set(v___x_2531_, 1, v___x_2529_);
return v___x_2531_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10(void){
_start:
{
lean_object* v___x_2532_; lean_object* v___x_2533_; lean_object* v___x_2534_; 
v___x_2532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__3);
v___x_2533_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9);
v___x_2534_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2534_, 0, v___x_2533_);
lean_ctor_set(v___x_2534_, 1, v___x_2532_);
return v___x_2534_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11(void){
_start:
{
lean_object* v___x_2535_; lean_object* v___x_2536_; lean_object* v___x_2537_; 
v___x_2535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__10);
v___x_2536_ = lean_unsigned_to_nat(2u);
v___x_2537_ = lp_TensorEngine_TensorEngine_Solver_dense(v___x_2536_, v___x_2535_);
return v___x_2537_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12(void){
_start:
{
lean_object* v___x_2538_; lean_object* v___x_2539_; lean_object* v___x_2540_; 
v___x_2538_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__11);
v___x_2539_ = lean_unsigned_to_nat(0u);
v___x_2540_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2540_, 0, v___x_2539_);
lean_ctor_set(v___x_2540_, 1, v___x_2538_);
return v___x_2540_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13(void){
_start:
{
lean_object* v___x_2541_; lean_object* v___x_2542_; lean_object* v___x_2543_; 
v___x_2541_ = lean_box(0);
v___x_2542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__12);
v___x_2543_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2543_, 0, v___x_2542_);
lean_ctor_set(v___x_2543_, 1, v___x_2541_);
return v___x_2543_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14(void){
_start:
{
lean_object* v___x_2544_; lean_object* v___x_2545_; lean_object* v___x_2546_; lean_object* v___x_2547_; lean_object* v___x_2548_; lean_object* v___x_2549_; 
v___x_2544_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__13);
v___x_2545_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__4));
v___x_2546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__8);
v___x_2547_ = lean_box(0);
v___x_2548_ = lp_TensorEngine_TensorEngine_Solver_Controls_chain;
v___x_2549_ = lean_alloc_ctor(0, 8, 0);
lean_ctor_set(v___x_2549_, 0, v___x_2548_);
lean_ctor_set(v___x_2549_, 1, v___x_2547_);
lean_ctor_set(v___x_2549_, 2, v___x_2546_);
lean_ctor_set(v___x_2549_, 3, v___x_2545_);
lean_ctor_set(v___x_2549_, 4, v___x_2546_);
lean_ctor_set(v___x_2549_, 5, v___x_2544_);
lean_ctor_set(v___x_2549_, 6, v___x_2547_);
lean_ctor_set(v___x_2549_, 7, v___x_2547_);
return v___x_2549_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged(void){
_start:
{
lean_object* v___x_2550_; 
v___x_2550_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__14);
return v___x_2550_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0(void){
_start:
{
lean_object* v___x_2551_; lean_object* v___x_2552_; lean_object* v___x_2553_; 
v___x_2551_ = lean_box(0);
v___x_2552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged___closed__9);
v___x_2553_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2553_, 0, v___x_2552_);
lean_ctor_set(v___x_2553_, 1, v___x_2551_);
return v___x_2553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1(void){
_start:
{
lean_object* v___x_2554_; lean_object* v___x_2555_; lean_object* v___x_2556_; 
v___x_2554_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2555_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__0);
v___x_2556_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2556_, 0, v___x_2555_);
lean_ctor_set(v___x_2556_, 1, v___x_2554_);
return v___x_2556_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2(void){
_start:
{
lean_object* v___x_2557_; lean_object* v___x_2558_; lean_object* v___x_2559_; 
v___x_2557_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__3);
v___x_2558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__1);
v___x_2559_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2559_, 0, v___x_2558_);
lean_ctor_set(v___x_2559_, 1, v___x_2557_);
return v___x_2559_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3(void){
_start:
{
lean_object* v___x_2560_; lean_object* v___x_2561_; lean_object* v___x_2562_; 
v___x_2560_ = lean_box(0);
v___x_2561_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__2);
v___x_2562_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2562_, 0, v___x_2561_);
lean_ctor_set(v___x_2562_, 1, v___x_2560_);
return v___x_2562_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4(void){
_start:
{
lean_object* v___x_2563_; lean_object* v___x_2564_; 
v___x_2563_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2564_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2564_, 0, v___x_2563_);
return v___x_2564_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5(void){
_start:
{
lean_object* v___x_2565_; lean_object* v___x_2566_; lean_object* v___x_2567_; lean_object* v___x_2568_; 
v___x_2565_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__4);
v___x_2566_ = lean_box(0);
v___x_2567_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2568_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2568_, 0, v___x_2567_);
lean_ctor_set(v___x_2568_, 1, v___x_2566_);
lean_ctor_set(v___x_2568_, 2, v___x_2565_);
return v___x_2568_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7(void){
_start:
{
lean_object* v___x_2572_; lean_object* v___x_2573_; 
v___x_2572_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2573_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2573_, 0, v___x_2572_);
return v___x_2573_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8(void){
_start:
{
lean_object* v___x_2574_; lean_object* v___x_2575_; lean_object* v___x_2576_; lean_object* v___x_2577_; 
v___x_2574_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__7);
v___x_2575_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6));
v___x_2576_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2577_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2577_, 0, v___x_2576_);
lean_ctor_set(v___x_2577_, 1, v___x_2575_);
lean_ctor_set(v___x_2577_, 2, v___x_2574_);
return v___x_2577_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9(void){
_start:
{
lean_object* v___x_2578_; lean_object* v___x_2579_; lean_object* v___x_2580_; 
v___x_2578_ = lean_box(0);
v___x_2579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__8);
v___x_2580_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2580_, 0, v___x_2579_);
lean_ctor_set(v___x_2580_, 1, v___x_2578_);
return v___x_2580_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10(void){
_start:
{
lean_object* v___x_2581_; lean_object* v___x_2582_; lean_object* v___x_2583_; 
v___x_2581_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__9);
v___x_2582_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5);
v___x_2583_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2583_, 0, v___x_2582_);
lean_ctor_set(v___x_2583_, 1, v___x_2581_);
return v___x_2583_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11(void){
_start:
{
lean_object* v___x_2584_; lean_object* v___x_2585_; lean_object* v___x_2586_; 
v___x_2584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2585_ = lean_unsigned_to_nat(2u);
v___x_2586_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2586_, 0, v___x_2585_);
lean_ctor_set(v___x_2586_, 1, v___x_2584_);
return v___x_2586_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12(void){
_start:
{
lean_object* v___x_2587_; lean_object* v___x_2588_; lean_object* v___x_2589_; 
v___x_2587_ = lean_box(0);
v___x_2588_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11);
v___x_2589_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2589_, 0, v___x_2588_);
lean_ctor_set(v___x_2589_, 1, v___x_2587_);
return v___x_2589_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13(void){
_start:
{
lean_object* v___x_2590_; lean_object* v___x_2591_; lean_object* v___x_2592_; 
v___x_2590_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12);
v___x_2591_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__0);
v___x_2592_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2592_, 0, v___x_2591_);
lean_ctor_set(v___x_2592_, 1, v___x_2590_);
return v___x_2592_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14(void){
_start:
{
lean_object* v___x_2593_; lean_object* v___x_2594_; 
v___x_2593_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__13);
v___x_2594_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2594_, 0, v___x_2593_);
return v___x_2594_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15(void){
_start:
{
lean_object* v___x_2595_; lean_object* v___x_2596_; 
v___x_2595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__12);
v___x_2596_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2596_, 0, v___x_2595_);
return v___x_2596_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16(void){
_start:
{
lean_object* v___x_2597_; lean_object* v___x_2598_; lean_object* v___x_2599_; 
v___x_2597_ = lean_box(0);
v___x_2598_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__15);
v___x_2599_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2599_, 0, v___x_2598_);
lean_ctor_set(v___x_2599_, 1, v___x_2597_);
return v___x_2599_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17(void){
_start:
{
lean_object* v___x_2600_; lean_object* v___x_2601_; lean_object* v___x_2602_; 
v___x_2600_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__16);
v___x_2601_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__14);
v___x_2602_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2602_, 0, v___x_2601_);
lean_ctor_set(v___x_2602_, 1, v___x_2600_);
return v___x_2602_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18(void){
_start:
{
lean_object* v___x_2603_; lean_object* v___x_2604_; lean_object* v___x_2605_; 
v___x_2603_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__17);
v___x_2604_ = lean_unsigned_to_nat(0u);
v___x_2605_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2605_, 0, v___x_2604_);
lean_ctor_set(v___x_2605_, 1, v___x_2603_);
return v___x_2605_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19(void){
_start:
{
lean_object* v___x_2606_; lean_object* v___x_2607_; lean_object* v___x_2608_; lean_object* v___x_2609_; 
v___x_2606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__18);
v___x_2607_ = lean_box(0);
v___x_2608_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2609_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2609_, 0, v___x_2608_);
lean_ctor_set(v___x_2609_, 1, v___x_2607_);
lean_ctor_set(v___x_2609_, 2, v___x_2606_);
return v___x_2609_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20(void){
_start:
{
lean_object* v___x_2610_; lean_object* v___x_2611_; lean_object* v___x_2612_; 
v___x_2610_ = lean_box(0);
v___x_2611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__19);
v___x_2612_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2612_, 0, v___x_2611_);
lean_ctor_set(v___x_2612_, 1, v___x_2610_);
return v___x_2612_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21(void){
_start:
{
lean_object* v___x_2613_; lean_object* v___x_2614_; lean_object* v___x_2615_; 
v___x_2613_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__20);
v___x_2614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__5);
v___x_2615_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2615_, 0, v___x_2614_);
lean_ctor_set(v___x_2615_, 1, v___x_2613_);
return v___x_2615_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22(void){
_start:
{
lean_object* v___x_2616_; lean_object* v___x_2617_; lean_object* v___x_2618_; lean_object* v___x_2619_; lean_object* v___x_2620_; lean_object* v___x_2621_; 
v___x_2616_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__21);
v___x_2617_ = lean_box(0);
v___x_2618_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__10);
v___x_2619_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__3);
v___x_2620_ = lp_TensorEngine_TensorEngine_Solver_Controls_chain;
v___x_2621_ = lean_alloc_ctor(0, 8, 0);
lean_ctor_set(v___x_2621_, 0, v___x_2620_);
lean_ctor_set(v___x_2621_, 1, v___x_2619_);
lean_ctor_set(v___x_2621_, 2, v___x_2618_);
lean_ctor_set(v___x_2621_, 3, v___x_2617_);
lean_ctor_set(v___x_2621_, 4, v___x_2616_);
lean_ctor_set(v___x_2621_, 5, v___x_2617_);
lean_ctor_set(v___x_2621_, 6, v___x_2617_);
lean_ctor_set(v___x_2621_, 7, v___x_2617_);
return v___x_2621_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_split(void){
_start:
{
lean_object* v___x_2622_; 
v___x_2622_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__22);
return v___x_2622_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0(void){
_start:
{
lean_object* v___x_2623_; lean_object* v___x_2624_; lean_object* v___x_2625_; 
v___x_2623_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__8);
v___x_2624_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2625_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2625_, 0, v___x_2624_);
lean_ctor_set(v___x_2625_, 1, v___x_2623_);
return v___x_2625_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5(void){
_start:
{
lean_object* v___x_2638_; lean_object* v___x_2639_; lean_object* v___x_2640_; lean_object* v___x_2641_; lean_object* v___x_2642_; lean_object* v___x_2643_; lean_object* v___x_2644_; 
v___x_2638_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__4));
v___x_2639_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__0);
v___x_2640_ = lean_box(0);
v___x_2641_ = lean_unsigned_to_nat(2u);
v___x_2642_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__10);
v___x_2643_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__3));
v___x_2644_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2644_, 0, v___x_2643_);
lean_ctor_set(v___x_2644_, 1, v___x_2642_);
lean_ctor_set(v___x_2644_, 2, v___x_2641_);
lean_ctor_set(v___x_2644_, 3, v___x_2640_);
lean_ctor_set(v___x_2644_, 4, v___x_2639_);
lean_ctor_set(v___x_2644_, 5, v___x_2638_);
lean_ctor_set(v___x_2644_, 6, v___x_2640_);
lean_ctor_set(v___x_2644_, 7, v___x_2640_);
lean_ctor_set(v___x_2644_, 8, v___x_2640_);
return v___x_2644_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6(void){
_start:
{
lean_object* v___x_2645_; lean_object* v___x_2646_; lean_object* v___x_2647_; 
v___x_2645_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2646_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5);
v___x_2647_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2647_, 0, v___x_2646_);
lean_ctor_set(v___x_2647_, 1, v___x_2645_);
return v___x_2647_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7(void){
_start:
{
lean_object* v___x_2648_; lean_object* v___x_2649_; lean_object* v___x_2650_; 
v___x_2648_ = lean_box(0);
v___x_2649_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__6);
v___x_2650_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2650_, 0, v___x_2649_);
lean_ctor_set(v___x_2650_, 1, v___x_2648_);
return v___x_2650_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8(void){
_start:
{
lean_object* v___x_2651_; lean_object* v___x_2652_; lean_object* v___x_2653_; 
v___x_2651_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__7);
v___x_2652_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__6);
v___x_2653_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2653_, 0, v___x_2652_);
lean_ctor_set(v___x_2653_, 1, v___x_2651_);
return v___x_2653_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9(void){
_start:
{
lean_object* v___x_2654_; lean_object* v___x_2655_; lean_object* v___x_2656_; 
v___x_2654_ = lean_box(0);
v___x_2655_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__8);
v___x_2656_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2656_, 0, v___x_2655_);
lean_ctor_set(v___x_2656_, 1, v___x_2654_);
return v___x_2656_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10(void){
_start:
{
lean_object* v___x_2657_; lean_object* v___x_2658_; 
v___x_2657_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5);
v___x_2658_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2658_, 0, v___x_2657_);
return v___x_2658_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11(void){
_start:
{
lean_object* v___x_2659_; lean_object* v___x_2660_; lean_object* v___x_2661_; lean_object* v___x_2662_; 
v___x_2659_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__10);
v___x_2660_ = lean_box(0);
v___x_2661_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__5);
v___x_2662_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2662_, 0, v___x_2661_);
lean_ctor_set(v___x_2662_, 1, v___x_2660_);
lean_ctor_set(v___x_2662_, 2, v___x_2659_);
return v___x_2662_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13(void){
_start:
{
lean_object* v___x_2666_; lean_object* v___x_2667_; lean_object* v___x_2668_; 
v___x_2666_ = lean_box(0);
v___x_2667_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__11);
v___x_2668_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2668_, 0, v___x_2667_);
lean_ctor_set(v___x_2668_, 1, v___x_2666_);
return v___x_2668_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14(void){
_start:
{
lean_object* v___x_2669_; lean_object* v___x_2670_; 
v___x_2669_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13);
v___x_2670_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2670_, 0, v___x_2669_);
return v___x_2670_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15(void){
_start:
{
lean_object* v___x_2671_; lean_object* v___x_2672_; 
v___x_2671_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__13);
v___x_2672_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2672_, 0, v___x_2671_);
return v___x_2672_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16(void){
_start:
{
lean_object* v___x_2673_; lean_object* v___x_2674_; lean_object* v___x_2675_; 
v___x_2673_ = lean_box(0);
v___x_2674_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__15);
v___x_2675_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2675_, 0, v___x_2674_);
lean_ctor_set(v___x_2675_, 1, v___x_2673_);
return v___x_2675_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17(void){
_start:
{
lean_object* v___x_2676_; lean_object* v___x_2677_; lean_object* v___x_2678_; 
v___x_2676_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__16);
v___x_2677_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__14);
v___x_2678_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2678_, 0, v___x_2677_);
lean_ctor_set(v___x_2678_, 1, v___x_2676_);
return v___x_2678_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18(void){
_start:
{
lean_object* v___x_2679_; lean_object* v___x_2680_; lean_object* v___x_2681_; 
v___x_2679_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__17);
v___x_2680_ = lean_unsigned_to_nat(0u);
v___x_2681_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2681_, 0, v___x_2680_);
lean_ctor_set(v___x_2681_, 1, v___x_2679_);
return v___x_2681_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19(void){
_start:
{
lean_object* v___x_2682_; lean_object* v___x_2683_; lean_object* v___x_2684_; lean_object* v___x_2685_; 
v___x_2682_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__18);
v___x_2683_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__12));
v___x_2684_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__5);
v___x_2685_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2685_, 0, v___x_2684_);
lean_ctor_set(v___x_2685_, 1, v___x_2683_);
lean_ctor_set(v___x_2685_, 2, v___x_2682_);
return v___x_2685_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20(void){
_start:
{
lean_object* v___x_2686_; lean_object* v___x_2687_; lean_object* v___x_2688_; 
v___x_2686_ = lean_box(0);
v___x_2687_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__19);
v___x_2688_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2688_, 0, v___x_2687_);
lean_ctor_set(v___x_2688_, 1, v___x_2686_);
return v___x_2688_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21(void){
_start:
{
lean_object* v___x_2689_; lean_object* v___x_2690_; lean_object* v___x_2691_; 
v___x_2689_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__20);
v___x_2690_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__11);
v___x_2691_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2691_, 0, v___x_2690_);
lean_ctor_set(v___x_2691_, 1, v___x_2689_);
return v___x_2691_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22(void){
_start:
{
lean_object* v___x_2692_; lean_object* v___x_2693_; lean_object* v___x_2694_; 
v___x_2692_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7, &lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp___closed__7);
v___x_2693_ = lean_unsigned_to_nat(1u);
v___x_2694_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2694_, 0, v___x_2693_);
lean_ctor_set(v___x_2694_, 1, v___x_2692_);
return v___x_2694_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23(void){
_start:
{
lean_object* v___x_2695_; lean_object* v___x_2696_; lean_object* v___x_2697_; 
v___x_2695_ = lean_box(0);
v___x_2696_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__22);
v___x_2697_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2697_, 0, v___x_2696_);
lean_ctor_set(v___x_2697_, 1, v___x_2695_);
return v___x_2697_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24(void){
_start:
{
lean_object* v___x_2698_; lean_object* v___x_2699_; lean_object* v___x_2700_; 
v___x_2698_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__23);
v___x_2699_ = lean_unsigned_to_nat(2u);
v___x_2700_ = lp_TensorEngine_TensorEngine_Solver_dense(v___x_2699_, v___x_2698_);
return v___x_2700_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25(void){
_start:
{
lean_object* v___x_2701_; lean_object* v___x_2702_; lean_object* v___x_2703_; lean_object* v___x_2704_; 
v___x_2701_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__24);
v___x_2702_ = lean_unsigned_to_nat(1u);
v___x_2703_ = lean_unsigned_to_nat(0u);
v___x_2704_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2704_, 0, v___x_2703_);
lean_ctor_set(v___x_2704_, 1, v___x_2702_);
lean_ctor_set(v___x_2704_, 2, v___x_2701_);
return v___x_2704_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26(void){
_start:
{
lean_object* v___x_2705_; lean_object* v___x_2706_; lean_object* v___x_2707_; 
v___x_2705_ = lean_box(0);
v___x_2706_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__25);
v___x_2707_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2707_, 0, v___x_2706_);
lean_ctor_set(v___x_2707_, 1, v___x_2705_);
return v___x_2707_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27(void){
_start:
{
lean_object* v___x_2708_; lean_object* v___x_2709_; lean_object* v___x_2710_; lean_object* v___x_2711_; lean_object* v___x_2712_; lean_object* v___x_2713_; lean_object* v___x_2714_; 
v___x_2708_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__26);
v___x_2709_ = lean_box(0);
v___x_2710_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__12));
v___x_2711_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__21);
v___x_2712_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__9);
v___x_2713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__5);
v___x_2714_ = lean_alloc_ctor(0, 8, 0);
lean_ctor_set(v___x_2714_, 0, v___x_2713_);
lean_ctor_set(v___x_2714_, 1, v___x_2712_);
lean_ctor_set(v___x_2714_, 2, v___x_2711_);
lean_ctor_set(v___x_2714_, 3, v___x_2710_);
lean_ctor_set(v___x_2714_, 4, v___x_2711_);
lean_ctor_set(v___x_2714_, 5, v___x_2709_);
lean_ctor_set(v___x_2714_, 6, v___x_2708_);
lean_ctor_set(v___x_2714_, 7, v___x_2709_);
return v___x_2714_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched(void){
_start:
{
lean_object* v___x_2715_; 
v___x_2715_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27, &lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched___closed__27);
return v___x_2715_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0(void){
_start:
{
lean_object* v___x_2716_; lean_object* v___x_2717_; lean_object* v___x_2718_; 
v___x_2716_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1);
v___x_2717_ = lean_unsigned_to_nat(1u);
v___x_2718_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2718_, 0, v___x_2717_);
lean_ctor_set(v___x_2718_, 1, v___x_2716_);
return v___x_2718_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1(void){
_start:
{
lean_object* v___x_2719_; lean_object* v___x_2720_; lean_object* v___x_2721_; 
v___x_2719_ = lean_box(0);
v___x_2720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__0);
v___x_2721_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2721_, 0, v___x_2720_);
lean_ctor_set(v___x_2721_, 1, v___x_2719_);
return v___x_2721_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2(void){
_start:
{
lean_object* v___x_2722_; lean_object* v___x_2723_; lean_object* v___x_2724_; 
v___x_2722_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__1);
v___x_2723_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp___closed__4);
v___x_2724_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2724_, 0, v___x_2723_);
lean_ctor_set(v___x_2724_, 1, v___x_2722_);
return v___x_2724_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3(void){
_start:
{
lean_object* v___x_2725_; lean_object* v___x_2726_; lean_object* v___x_2727_; 
v___x_2725_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2726_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__2);
v___x_2727_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2727_, 0, v___x_2726_);
lean_ctor_set(v___x_2727_, 1, v___x_2725_);
return v___x_2727_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4(void){
_start:
{
lean_object* v___x_2728_; lean_object* v___x_2729_; lean_object* v___x_2730_; 
v___x_2728_ = lean_box(0);
v___x_2729_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__3);
v___x_2730_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2730_, 0, v___x_2729_);
lean_ctor_set(v___x_2730_, 1, v___x_2728_);
return v___x_2730_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9(void){
_start:
{
lean_object* v___x_2741_; lean_object* v___x_2742_; lean_object* v___x_2743_; 
v___x_2741_ = lean_box(0);
v___x_2742_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2743_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2743_, 0, v___x_2742_);
lean_ctor_set(v___x_2743_, 1, v___x_2741_);
return v___x_2743_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10(void){
_start:
{
lean_object* v___x_2744_; lean_object* v___x_2745_; lean_object* v___x_2746_; 
v___x_2744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__9);
v___x_2745_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2746_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2746_, 0, v___x_2745_);
lean_ctor_set(v___x_2746_, 1, v___x_2744_);
return v___x_2746_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11(void){
_start:
{
lean_object* v___x_2747_; lean_object* v___x_2748_; lean_object* v___x_2749_; 
v___x_2747_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2748_ = lean_unsigned_to_nat(0u);
v___x_2749_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2749_, 0, v___x_2748_);
lean_ctor_set(v___x_2749_, 1, v___x_2747_);
return v___x_2749_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12(void){
_start:
{
lean_object* v___x_2750_; lean_object* v___x_2751_; lean_object* v___x_2752_; 
v___x_2750_ = lean_box(0);
v___x_2751_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__11);
v___x_2752_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2752_, 0, v___x_2751_);
lean_ctor_set(v___x_2752_, 1, v___x_2750_);
return v___x_2752_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13(void){
_start:
{
lean_object* v___x_2753_; lean_object* v___x_2754_; lean_object* v___x_2755_; lean_object* v___x_2756_; lean_object* v___x_2757_; lean_object* v___x_2758_; lean_object* v___x_2759_; lean_object* v___x_2760_; 
v___x_2753_ = lean_box(0);
v___x_2754_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__12);
v___x_2755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10);
v___x_2756_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5));
v___x_2757_ = lean_unsigned_to_nat(1u);
v___x_2758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4);
v___x_2759_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__8));
v___x_2760_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2760_, 0, v___x_2759_);
lean_ctor_set(v___x_2760_, 1, v___x_2758_);
lean_ctor_set(v___x_2760_, 2, v___x_2757_);
lean_ctor_set(v___x_2760_, 3, v___x_2756_);
lean_ctor_set(v___x_2760_, 4, v___x_2755_);
lean_ctor_set(v___x_2760_, 5, v___x_2754_);
lean_ctor_set(v___x_2760_, 6, v___x_2753_);
lean_ctor_set(v___x_2760_, 7, v___x_2753_);
lean_ctor_set(v___x_2760_, 8, v___x_2753_);
return v___x_2760_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14(void){
_start:
{
lean_object* v___x_2761_; lean_object* v___x_2762_; 
v___x_2761_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__13);
v___x_2762_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2762_, 0, v___x_2761_);
return v___x_2762_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15(void){
_start:
{
lean_object* v___x_2763_; lean_object* v___x_2764_; lean_object* v___x_2765_; 
v___x_2763_ = lean_box(0);
v___x_2764_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__0);
v___x_2765_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2765_, 0, v___x_2764_);
lean_ctor_set(v___x_2765_, 1, v___x_2763_);
return v___x_2765_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16(void){
_start:
{
lean_object* v___x_2766_; lean_object* v___x_2767_; lean_object* v___x_2768_; 
v___x_2766_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__15);
v___x_2767_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0, &lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Certificate_at___closed__0);
v___x_2768_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2768_, 0, v___x_2767_);
lean_ctor_set(v___x_2768_, 1, v___x_2766_);
return v___x_2768_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17(void){
_start:
{
lean_object* v___x_2769_; lean_object* v___x_2770_; 
v___x_2769_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__16);
v___x_2770_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2770_, 0, v___x_2769_);
return v___x_2770_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18(void){
_start:
{
lean_object* v___x_2771_; lean_object* v___x_2772_; lean_object* v___x_2773_; lean_object* v___x_2774_; lean_object* v___x_2775_; lean_object* v___x_2776_; lean_object* v___x_2777_; lean_object* v___x_2778_; 
v___x_2771_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__17);
v___x_2772_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__14);
v___x_2773_ = lean_box(0);
v___x_2774_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6));
v___x_2775_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2776_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5));
v___x_2777_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__4);
v___x_2778_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_2778_, 0, v___x_2777_);
lean_ctor_set(v___x_2778_, 1, v___x_2776_);
lean_ctor_set(v___x_2778_, 2, v___x_2775_);
lean_ctor_set(v___x_2778_, 3, v___x_2774_);
lean_ctor_set(v___x_2778_, 4, v___x_2773_);
lean_ctor_set(v___x_2778_, 5, v___x_2772_);
lean_ctor_set(v___x_2778_, 6, v___x_2771_);
return v___x_2778_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch(void){
_start:
{
lean_object* v___x_2779_; 
v___x_2779_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__18);
return v___x_2779_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0(void){
_start:
{
lean_object* v___x_2780_; lean_object* v___x_2781_; lean_object* v___x_2782_; 
v___x_2780_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1, &lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_stepOk___closed__1);
v___x_2781_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2782_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2782_, 0, v___x_2781_);
lean_ctor_set(v___x_2782_, 1, v___x_2780_);
return v___x_2782_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1(void){
_start:
{
lean_object* v___x_2783_; lean_object* v___x_2784_; lean_object* v___x_2785_; 
v___x_2783_ = lean_box(0);
v___x_2784_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__0);
v___x_2785_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2785_, 0, v___x_2784_);
lean_ctor_set(v___x_2785_, 1, v___x_2783_);
return v___x_2785_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2(void){
_start:
{
lean_object* v___x_2786_; lean_object* v___x_2787_; lean_object* v___x_2788_; lean_object* v___x_2789_; lean_object* v___x_2790_; lean_object* v___x_2791_; lean_object* v___x_2792_; lean_object* v___x_2793_; 
v___x_2786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0, &lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows___closed__0);
v___x_2787_ = lean_box(0);
v___x_2788_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__10);
v___x_2789_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5));
v___x_2790_ = lean_unsigned_to_nat(1u);
v___x_2791_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1);
v___x_2792_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__8));
v___x_2793_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v___x_2793_, 0, v___x_2792_);
lean_ctor_set(v___x_2793_, 1, v___x_2791_);
lean_ctor_set(v___x_2793_, 2, v___x_2790_);
lean_ctor_set(v___x_2793_, 3, v___x_2789_);
lean_ctor_set(v___x_2793_, 4, v___x_2788_);
lean_ctor_set(v___x_2793_, 5, v___x_2787_);
lean_ctor_set(v___x_2793_, 6, v___x_2787_);
lean_ctor_set(v___x_2793_, 7, v___x_2787_);
lean_ctor_set(v___x_2793_, 8, v___x_2786_);
return v___x_2793_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3(void){
_start:
{
lean_object* v___x_2794_; lean_object* v___x_2795_; 
v___x_2794_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__2);
v___x_2795_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_2795_, 0, v___x_2794_);
return v___x_2795_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4(void){
_start:
{
lean_object* v___x_2796_; lean_object* v___x_2797_; lean_object* v___x_2798_; lean_object* v___x_2799_; lean_object* v___x_2800_; lean_object* v___x_2801_; lean_object* v___x_2802_; lean_object* v___x_2803_; 
v___x_2796_ = lean_box(0);
v___x_2797_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__3);
v___x_2798_ = lean_box(0);
v___x_2799_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_split___closed__6));
v___x_2800_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace___closed__1);
v___x_2801_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch___closed__5));
v___x_2802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__1);
v___x_2803_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_2803_, 0, v___x_2802_);
lean_ctor_set(v___x_2803_, 1, v___x_2801_);
lean_ctor_set(v___x_2803_, 2, v___x_2800_);
lean_ctor_set(v___x_2803_, 3, v___x_2799_);
lean_ctor_set(v___x_2803_, 4, v___x_2798_);
lean_ctor_set(v___x_2803_, 5, v___x_2797_);
lean_ctor_set(v___x_2803_, 6, v___x_2796_);
return v___x_2803_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch(void){
_start:
{
lean_object* v___x_2804_; 
v___x_2804_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4, &lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4_once, _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch___closed__4);
return v___x_2804_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_Check(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp = _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_pruningLp);
lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows = _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_pruningBaseRows);
lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace = _init_lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_pruningTrace);
lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace = _init_lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_retargetedPruningTrace);
lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp = _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowLp);
lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace = _init_lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_selectedRowTrace);
lp_TensorEngine_TensorEngine_Solver_Controls_lp = _init_lp_TensorEngine_TensorEngine_Solver_Controls_lp();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_lp);
lp_TensorEngine_TensorEngine_Solver_Controls_chain = _init_lp_TensorEngine_TensorEngine_Solver_Controls_chain();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_chain);
lp_TensorEngine_TensorEngine_Solver_Controls_gauged = _init_lp_TensorEngine_TensorEngine_Solver_Controls_gauged();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_gauged);
lp_TensorEngine_TensorEngine_Solver_Controls_split = _init_lp_TensorEngine_TensorEngine_Solver_Controls_split();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_split);
lp_TensorEngine_TensorEngine_Solver_Controls_branched = _init_lp_TensorEngine_TensorEngine_Solver_Controls_branched();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_branched);
lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch = _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedFeasibleSearch);
lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch = _init_lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Solver_Controls_wrongPinnedInfeasibleSearch);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
