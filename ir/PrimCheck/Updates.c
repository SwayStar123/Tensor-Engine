// Lean compiler output
// Module: PrimCheck.Updates
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Updates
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
double l_Float_ofScientific(lean_object*, uint8_t, lean_object*);
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
double lean_float_of_nat(lean_object*);
lean_object* lean_array_fget_borrowed(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
double lean_float_mul(double, double);
lean_object* l_List_finRange(lean_object*);
double lean_float_add(double, double);
double lean_float_div(double, double);
lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
double lean_float_negate(double);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
double sqrt(double);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0;
static const lean_array_object lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__1_value;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3(lean_object*, double, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7(lean_object*, lean_object*, double, double, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4(lean_object*, lean_object*, double, double, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3(lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "orthogonalise"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "nsConsts"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__4___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__5___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__6___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__6;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
static double _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0(void){
_start:
{
lean_object* v___x_1_; uint8_t v___x_2_; lean_object* v___x_3_; double v___x_4_; 
v___x_1_ = lean_unsigned_to_nat(4u);
v___x_2_ = 1;
v___x_3_ = lean_unsigned_to_nat(34445u);
v___x_4_ = l_Float_ofScientific(v___x_3_, v___x_2_, v___x_1_);
return v___x_4_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0(void){
_start:
{
double v___x_5_; 
v___x_5_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0___closed__0);
return v___x_5_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0(void){
_start:
{
lean_object* v___x_6_; uint8_t v___x_7_; lean_object* v___x_8_; double v___x_9_; 
v___x_6_ = lean_unsigned_to_nat(4u);
v___x_7_ = 1;
v___x_8_ = lean_unsigned_to_nat(47750u);
v___x_9_ = l_Float_ofScientific(v___x_8_, v___x_7_, v___x_6_);
return v___x_9_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1(void){
_start:
{
double v___x_10_; double v___x_11_; 
v___x_10_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__0);
v___x_11_ = lean_float_negate(v___x_10_);
return v___x_11_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1(void){
_start:
{
double v___x_12_; 
v___x_12_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1___closed__1);
return v___x_12_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0(void){
_start:
{
lean_object* v___x_13_; uint8_t v___x_14_; lean_object* v___x_15_; double v___x_16_; 
v___x_13_ = lean_unsigned_to_nat(4u);
v___x_14_ = 1;
v___x_15_ = lean_unsigned_to_nat(20315u);
v___x_16_ = l_Float_ofScientific(v___x_15_, v___x_14_, v___x_13_);
return v___x_16_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2(void){
_start:
{
double v___x_17_; 
v___x_17_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2___closed__0);
return v___x_17_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0(void){
_start:
{
lean_object* v___x_18_; double v___x_19_; 
v___x_18_ = lean_unsigned_to_nat(0u);
v___x_19_ = lean_float_of_nat(v___x_18_);
return v___x_19_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(lean_object* v_x_22_, lean_object* v_i_23_, lean_object* v_j_24_){
_start:
{
lean_object* v___y_26_; lean_object* v___x_32_; uint8_t v___x_33_; 
v___x_32_ = lean_array_get_size(v_x_22_);
v___x_33_ = lean_nat_dec_lt(v_i_23_, v___x_32_);
if (v___x_33_ == 0)
{
lean_object* v___x_34_; 
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__1));
v___y_26_ = v___x_34_;
goto v___jp_25_;
}
else
{
lean_object* v___x_35_; 
v___x_35_ = lean_array_fget_borrowed(v_x_22_, v_i_23_);
v___y_26_ = v___x_35_;
goto v___jp_25_;
}
v___jp_25_:
{
lean_object* v___x_27_; uint8_t v___x_28_; 
v___x_27_ = lean_array_get_size(v___y_26_);
v___x_28_ = lean_nat_dec_lt(v_j_24_, v___x_27_);
if (v___x_28_ == 0)
{
double v___x_29_; 
v___x_29_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0);
return v___x_29_;
}
else
{
lean_object* v___x_30_; double v___x_31_; 
v___x_30_ = lean_array_fget_borrowed(v___y_26_, v_j_24_);
v___x_31_ = lean_unbox_float(v___x_30_);
return v___x_31_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___boxed(lean_object* v_x_36_, lean_object* v_i_37_, lean_object* v_j_38_){
_start:
{
double v_res_39_; lean_object* v_r_40_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v_x_36_, v_i_37_, v_j_38_);
lean_dec(v_j_38_);
lean_dec(v_i_37_);
lean_dec_ref(v_x_36_);
v_r_40_ = lean_box_float(v_res_39_);
return v_r_40_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4(lean_object* v_p_41_, lean_object* v_q_42_, lean_object* v_x_43_, lean_object* v_i_44_, lean_object* v_j_45_){
_start:
{
double v___x_46_; 
v___x_46_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v_x_43_, v_i_44_, v_j_45_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___boxed(lean_object* v_p_47_, lean_object* v_q_48_, lean_object* v_x_49_, lean_object* v_i_50_, lean_object* v_j_51_){
_start:
{
double v_res_52_; lean_object* v_r_53_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4(v_p_47_, v_q_48_, v_x_49_, v_i_50_, v_j_51_);
lean_dec(v_j_51_);
lean_dec(v_i_50_);
lean_dec_ref(v_x_49_);
lean_dec(v_q_48_);
lean_dec(v_p_47_);
v_r_53_ = lean_box_float(v_res_52_);
return v_r_53_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v___x_54_, lean_object* v___y_55_, lean_object* v___y_56_){
_start:
{
double v___x_57_; 
v___x_57_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v___x_54_, v___y_55_, v___y_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v___x_58_, lean_object* v___y_59_, lean_object* v___y_60_){
_start:
{
double v_res_61_; lean_object* v_r_62_; 
v_res_61_ = lp_TensorEngine_run___lam__0(v___x_58_, v___y_59_, v___y_60_);
lean_dec(v___y_60_);
lean_dec(v___y_59_);
lean_dec_ref(v___x_58_);
v_r_62_ = lean_box_float(v_res_61_);
return v_r_62_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0(lean_object* v_g_63_, lean_object* v_i_64_, lean_object* v_j_65_){
_start:
{
lean_object* v___x_66_; double v___x_67_; double v___x_68_; double v___x_69_; 
v___x_66_ = lean_apply_2(v_g_63_, v_i_64_, v_j_65_);
v___x_67_ = lean_unbox_float(v___x_66_);
v___x_68_ = lean_unbox_float(v___x_66_);
lean_dec_ref(v___x_66_);
v___x_69_ = lean_float_mul(v___x_67_, v___x_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0___boxed(lean_object* v_g_70_, lean_object* v_i_71_, lean_object* v_j_72_){
_start:
{
double v_res_73_; lean_object* v_r_74_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0(v_g_70_, v_i_71_, v_j_72_);
v_r_74_ = lean_box_float(v_res_73_);
return v_r_74_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6(lean_object* v_f_75_, double v_x_76_, lean_object* v_x_77_){
_start:
{
if (lean_obj_tag(v_x_77_) == 0)
{
lean_dec_ref(v_f_75_);
return v_x_76_;
}
else
{
lean_object* v_head_78_; lean_object* v_tail_79_; lean_object* v___x_80_; double v___x_81_; double v___x_82_; 
v_head_78_ = lean_ctor_get(v_x_77_, 0);
lean_inc(v_head_78_);
v_tail_79_ = lean_ctor_get(v_x_77_, 1);
lean_inc(v_tail_79_);
lean_dec_ref_known(v_x_77_, 2);
lean_inc_ref(v_f_75_);
v___x_80_ = lean_apply_1(v_f_75_, v_head_78_);
v___x_81_ = lean_unbox_float(v___x_80_);
lean_dec_ref(v___x_80_);
v___x_82_ = lean_float_add(v_x_76_, v___x_81_);
v_x_76_ = v___x_82_;
v_x_77_ = v_tail_79_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6___boxed(lean_object* v_f_84_, lean_object* v_x_85_, lean_object* v_x_86_){
_start:
{
double v_x_1972__boxed_87_; double v_res_88_; lean_object* v_r_89_; 
v_x_1972__boxed_87_ = lean_unbox_float(v_x_85_);
lean_dec_ref(v_x_85_);
v_res_88_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6(v_f_84_, v_x_1972__boxed_87_, v_x_86_);
v_r_89_ = lean_box_float(v_res_88_);
return v_r_89_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(lean_object* v_n_90_, lean_object* v_f_91_){
_start:
{
double v___x_92_; lean_object* v___x_93_; double v___x_94_; 
v___x_92_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg___closed__0);
v___x_93_ = l_List_finRange(v_n_90_);
v___x_94_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5_spec__6(v_f_91_, v___x_92_, v___x_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5___boxed(lean_object* v_n_95_, lean_object* v_f_96_){
_start:
{
double v_res_97_; lean_object* v_r_98_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_n_95_, v_f_96_);
v_r_98_ = lean_box_float(v_res_97_);
return v_r_98_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1(lean_object* v_g_99_, lean_object* v_q_100_, lean_object* v_i_101_){
_start:
{
lean_object* v___f_102_; double v___x_103_; 
v___f_102_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__0___boxed), 3, 2);
lean_closure_set(v___f_102_, 0, v_g_99_);
lean_closure_set(v___f_102_, 1, v_i_101_);
v___x_103_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_q_100_, v___f_102_);
return v___x_103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1___boxed(lean_object* v_g_104_, lean_object* v_q_105_, lean_object* v_i_106_){
_start:
{
double v_res_107_; lean_object* v_r_108_; 
v_res_107_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1(v_g_104_, v_q_105_, v_i_106_);
v_r_108_ = lean_box_float(v_res_107_);
return v_r_108_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3(lean_object* v_p_109_, lean_object* v_q_110_, lean_object* v_g_111_){
_start:
{
lean_object* v___f_112_; double v___x_113_; double v___x_114_; 
v___f_112_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___lam__1___boxed), 3, 2);
lean_closure_set(v___f_112_, 0, v_g_111_);
lean_closure_set(v___f_112_, 1, v_q_110_);
v___x_113_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_p_109_, v___f_112_);
v___x_114_ = sqrt(v___x_113_);
return v___x_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3___boxed(lean_object* v_p_115_, lean_object* v_q_116_, lean_object* v_g_117_){
_start:
{
double v_res_118_; lean_object* v_r_119_; 
v_res_118_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3(v_p_115_, v_q_116_, v_g_117_);
v_r_119_ = lean_box_float(v_res_118_);
return v_r_119_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0(lean_object* v_g_120_, double v_d_121_, lean_object* v_i_122_, lean_object* v_j_123_){
_start:
{
lean_object* v___x_124_; double v___x_125_; double v___x_126_; 
v___x_124_ = lean_apply_2(v_g_120_, v_i_122_, v_j_123_);
v___x_125_ = lean_unbox_float(v___x_124_);
lean_dec_ref(v___x_124_);
v___x_126_ = lean_float_div(v___x_125_, v_d_121_);
return v___x_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0___boxed(lean_object* v_g_127_, lean_object* v_d_128_, lean_object* v_i_129_, lean_object* v_j_130_){
_start:
{
double v_d_boxed_131_; double v_res_132_; lean_object* v_r_133_; 
v_d_boxed_131_ = lean_unbox_float(v_d_128_);
lean_dec_ref(v_d_128_);
v_res_132_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0(v_g_127_, v_d_boxed_131_, v_i_129_, v_j_130_);
v_r_133_ = lean_box_float(v_res_132_);
return v_r_133_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2(lean_object* v___x_134_, lean_object* v___y_135_, lean_object* v___y_136_){
_start:
{
double v___x_137_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v___x_134_, v___y_136_, v___y_135_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2___boxed(lean_object* v___x_138_, lean_object* v___y_139_, lean_object* v___y_140_){
_start:
{
double v_res_141_; lean_object* v_r_142_; 
v_res_141_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2(v___x_138_, v___y_139_, v___y_140_);
lean_dec(v___y_140_);
lean_dec(v___y_139_);
lean_dec_ref(v___x_138_);
v_r_142_ = lean_box_float(v_res_141_);
return v_r_142_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0(lean_object* v_x_143_, lean_object* v___y_144_, lean_object* v___y_145_){
_start:
{
double v___x_146_; 
v___x_146_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v_x_143_, v___y_144_, v___y_145_);
return v___x_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0___boxed(lean_object* v_x_147_, lean_object* v___y_148_, lean_object* v___y_149_){
_start:
{
double v_res_150_; lean_object* v_r_151_; 
v_res_150_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0(v_x_147_, v___y_148_, v___y_149_);
lean_dec(v___y_149_);
lean_dec(v___y_148_);
lean_dec_ref(v_x_147_);
v_r_151_ = lean_box_float(v_res_150_);
return v_r_151_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0(lean_object* v_x_152_, lean_object* v___y_153_, lean_object* v___y_154_){
_start:
{
lean_object* v___x_155_; double v___x_156_; 
v___x_155_ = lean_apply_2(v_x_152_, v___y_154_, v___y_153_);
v___x_156_ = lean_unbox_float(v___x_155_);
lean_dec_ref(v___x_155_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0___boxed(lean_object* v_x_157_, lean_object* v___y_158_, lean_object* v___y_159_){
_start:
{
double v_res_160_; lean_object* v_r_161_; 
v_res_160_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0(v_x_157_, v___y_158_, v___y_159_);
v_r_161_ = lean_box_float(v_res_160_);
return v_r_161_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0(lean_object* v___x_162_, lean_object* v_i_163_, lean_object* v_B_164_, lean_object* v_j_165_, lean_object* v_k_166_){
_start:
{
double v___x_167_; lean_object* v___x_168_; double v___x_169_; double v___x_170_; 
v___x_167_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v___x_162_, v_i_163_, v_k_166_);
v___x_168_ = lean_apply_2(v_B_164_, v_k_166_, v_j_165_);
v___x_169_ = lean_unbox_float(v___x_168_);
lean_dec_ref(v___x_168_);
v___x_170_ = lean_float_mul(v___x_167_, v___x_169_);
return v___x_170_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0___boxed(lean_object* v___x_171_, lean_object* v_i_172_, lean_object* v_B_173_, lean_object* v_j_174_, lean_object* v_k_175_){
_start:
{
double v_res_176_; lean_object* v_r_177_; 
v_res_176_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0(v___x_171_, v_i_172_, v_B_173_, v_j_174_, v_k_175_);
lean_dec(v_i_172_);
lean_dec_ref(v___x_171_);
v_r_177_ = lean_box_float(v_res_176_);
return v_r_177_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg(lean_object* v_p_178_, lean_object* v___x_179_, lean_object* v_q_180_, lean_object* v_B_181_, lean_object* v_i_182_, lean_object* v_j_183_){
_start:
{
lean_object* v___f_184_; double v___x_185_; 
v___f_184_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_184_, 0, v___x_179_);
lean_closure_set(v___f_184_, 1, v_i_182_);
lean_closure_set(v___f_184_, 2, v_B_181_);
lean_closure_set(v___f_184_, 3, v_j_183_);
v___x_185_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_q_180_, v___f_184_);
return v___x_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg___boxed(lean_object* v_p_186_, lean_object* v___x_187_, lean_object* v_q_188_, lean_object* v_B_189_, lean_object* v_i_190_, lean_object* v_j_191_){
_start:
{
double v_res_192_; lean_object* v_r_193_; 
v_res_192_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg(v_p_186_, v___x_187_, v_q_188_, v_B_189_, v_i_190_, v_j_191_);
lean_dec(v_p_186_);
v_r_193_ = lean_box_float(v_res_192_);
return v_r_193_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2(lean_object* v_x_194_, double v_a_195_, lean_object* v_p_196_, lean_object* v___x_197_, lean_object* v_i_198_, lean_object* v_j_199_){
_start:
{
lean_object* v___x_200_; double v___x_201_; double v___x_202_; double v___x_203_; double v___x_204_; 
lean_inc_ref(v_x_194_);
lean_inc(v_j_199_);
lean_inc(v_i_198_);
v___x_200_ = lean_apply_2(v_x_194_, v_i_198_, v_j_199_);
v___x_201_ = lean_unbox_float(v___x_200_);
lean_dec_ref(v___x_200_);
v___x_202_ = lean_float_mul(v_a_195_, v___x_201_);
lean_inc(v_p_196_);
v___x_203_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg(v_p_196_, v___x_197_, v_p_196_, v_x_194_, v_i_198_, v_j_199_);
lean_dec(v_p_196_);
v___x_204_ = lean_float_add(v___x_202_, v___x_203_);
return v___x_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2___boxed(lean_object* v_x_205_, lean_object* v_a_206_, lean_object* v_p_207_, lean_object* v___x_208_, lean_object* v_i_209_, lean_object* v_j_210_){
_start:
{
double v_a_boxed_211_; double v_res_212_; lean_object* v_r_213_; 
v_a_boxed_211_ = lean_unbox_float(v_a_206_);
lean_dec_ref(v_a_206_);
v_res_212_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2(v_x_205_, v_a_boxed_211_, v_p_207_, v___x_208_, v_i_209_, v_j_210_);
v_r_213_ = lean_box_float(v_res_212_);
return v_r_213_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0(lean_object* v___x_214_, lean_object* v_i_215_, double v_c_216_, lean_object* v_B_217_, lean_object* v_j_218_, lean_object* v_k_219_){
_start:
{
double v___x_220_; double v___x_221_; lean_object* v___x_222_; double v___x_223_; double v___x_224_; 
v___x_220_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v___x_214_, v_i_215_, v_k_219_);
v___x_221_ = lean_float_mul(v_c_216_, v___x_220_);
v___x_222_ = lean_apply_2(v_B_217_, v_k_219_, v_j_218_);
v___x_223_ = lean_unbox_float(v___x_222_);
lean_dec_ref(v___x_222_);
v___x_224_ = lean_float_mul(v___x_221_, v___x_223_);
return v___x_224_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0___boxed(lean_object* v___x_225_, lean_object* v_i_226_, lean_object* v_c_227_, lean_object* v_B_228_, lean_object* v_j_229_, lean_object* v_k_230_){
_start:
{
double v_c_boxed_231_; double v_res_232_; lean_object* v_r_233_; 
v_c_boxed_231_ = lean_unbox_float(v_c_227_);
lean_dec_ref(v_c_227_);
v_res_232_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0(v___x_225_, v_i_226_, v_c_boxed_231_, v_B_228_, v_j_229_, v_k_230_);
lean_dec(v_i_226_);
lean_dec_ref(v___x_225_);
v_r_233_ = lean_box_float(v_res_232_);
return v_r_233_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg(lean_object* v_p_234_, lean_object* v___x_235_, double v_c_236_, lean_object* v_q_237_, lean_object* v_B_238_, lean_object* v_i_239_, lean_object* v_j_240_){
_start:
{
lean_object* v___x_241_; lean_object* v___f_242_; double v___x_243_; 
v___x_241_ = lean_box_float(v_c_236_);
v___f_242_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_242_, 0, v___x_235_);
lean_closure_set(v___f_242_, 1, v_i_239_);
lean_closure_set(v___f_242_, 2, v___x_241_);
lean_closure_set(v___f_242_, 3, v_B_238_);
lean_closure_set(v___f_242_, 4, v_j_240_);
v___x_243_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_q_237_, v___f_242_);
return v___x_243_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg___boxed(lean_object* v_p_244_, lean_object* v___x_245_, lean_object* v_c_246_, lean_object* v_q_247_, lean_object* v_B_248_, lean_object* v_i_249_, lean_object* v_j_250_){
_start:
{
double v_c_boxed_251_; double v_res_252_; lean_object* v_r_253_; 
v_c_boxed_251_ = lean_unbox_float(v_c_246_);
lean_dec_ref(v_c_246_);
v_res_252_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg(v_p_244_, v___x_245_, v_c_boxed_251_, v_q_247_, v_B_248_, v_i_249_, v_j_250_);
lean_dec(v_p_244_);
v_r_253_ = lean_box_float(v_res_252_);
return v_r_253_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3(lean_object* v___x_254_, double v_b_255_, lean_object* v_p_256_, double v_c_257_, lean_object* v_s_258_, lean_object* v_i_259_, lean_object* v_j_260_){
_start:
{
double v___x_261_; double v___x_262_; double v___x_263_; double v___x_264_; 
v___x_261_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__4___redArg(v___x_254_, v_i_259_, v_j_260_);
v___x_262_ = lean_float_mul(v_b_255_, v___x_261_);
lean_inc(v_p_256_);
v___x_263_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg(v_p_256_, v___x_254_, v_c_257_, v_p_256_, v_s_258_, v_i_259_, v_j_260_);
lean_dec(v_p_256_);
v___x_264_ = lean_float_add(v___x_262_, v___x_263_);
return v___x_264_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3___boxed(lean_object* v___x_265_, lean_object* v_b_266_, lean_object* v_p_267_, lean_object* v_c_268_, lean_object* v_s_269_, lean_object* v_i_270_, lean_object* v_j_271_){
_start:
{
double v_b_boxed_272_; double v_c_boxed_273_; double v_res_274_; lean_object* v_r_275_; 
v_b_boxed_272_ = lean_unbox_float(v_b_266_);
lean_dec_ref(v_b_266_);
v_c_boxed_273_ = lean_unbox_float(v_c_268_);
lean_dec_ref(v_c_268_);
v_res_274_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3(v___x_265_, v_b_boxed_272_, v_p_267_, v_c_boxed_273_, v_s_269_, v_i_270_, v_j_271_);
v_r_275_ = lean_box_float(v_res_274_);
return v_r_275_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0(lean_object* v_A_276_, lean_object* v_i_277_, lean_object* v_B_278_, lean_object* v_j_279_, lean_object* v_k_280_){
_start:
{
lean_object* v___x_281_; lean_object* v___x_282_; double v___x_283_; double v___x_284_; double v___x_285_; 
lean_inc(v_k_280_);
v___x_281_ = lean_apply_2(v_A_276_, v_i_277_, v_k_280_);
v___x_282_ = lean_apply_2(v_B_278_, v_k_280_, v_j_279_);
v___x_283_ = lean_unbox_float(v___x_281_);
lean_dec_ref(v___x_281_);
v___x_284_ = lean_unbox_float(v___x_282_);
lean_dec_ref(v___x_282_);
v___x_285_ = lean_float_mul(v___x_283_, v___x_284_);
return v___x_285_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0___boxed(lean_object* v_A_286_, lean_object* v_i_287_, lean_object* v_B_288_, lean_object* v_j_289_, lean_object* v_k_290_){
_start:
{
double v_res_291_; lean_object* v_r_292_; 
v_res_291_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0(v_A_286_, v_i_287_, v_B_288_, v_j_289_, v_k_290_);
v_r_292_ = lean_box_float(v_res_291_);
return v_r_292_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg(lean_object* v_q_293_, lean_object* v_A_294_, lean_object* v_B_295_, lean_object* v_i_296_, lean_object* v_j_297_){
_start:
{
lean_object* v___f_298_; double v___x_299_; 
v___f_298_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_298_, 0, v_A_294_);
lean_closure_set(v___f_298_, 1, v_i_296_);
lean_closure_set(v___f_298_, 2, v_B_295_);
lean_closure_set(v___f_298_, 3, v_j_297_);
v___x_299_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3_spec__5(v_q_293_, v___f_298_);
return v___x_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg___boxed(lean_object* v_q_300_, lean_object* v_A_301_, lean_object* v_B_302_, lean_object* v_i_303_, lean_object* v_j_304_){
_start:
{
double v_res_305_; lean_object* v_r_306_; 
v_res_305_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg(v_q_300_, v_A_301_, v_B_302_, v_i_303_, v_j_304_);
v_r_306_ = lean_box_float(v_res_305_);
return v_r_306_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1(lean_object* v_q_307_, lean_object* v_x_308_, lean_object* v___f_309_, lean_object* v___y_310_, lean_object* v___y_311_){
_start:
{
double v___x_312_; 
v___x_312_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg(v_q_307_, v_x_308_, v___f_309_, v___y_310_, v___y_311_);
return v___x_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1___boxed(lean_object* v_q_313_, lean_object* v_x_314_, lean_object* v___f_315_, lean_object* v___y_316_, lean_object* v___y_317_){
_start:
{
double v_res_318_; lean_object* v_r_319_; 
v_res_318_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1(v_q_313_, v_x_314_, v___f_315_, v___y_316_, v___y_317_);
v_r_319_ = lean_box_float(v_res_318_);
return v_r_319_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7(lean_object* v_p_320_, lean_object* v_q_321_, double v_a_322_, double v_b_323_, double v_c_324_, lean_object* v_x_325_){
_start:
{
lean_object* v___f_326_; lean_object* v___f_327_; lean_object* v___x_328_; lean_object* v_s_329_; lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___f_332_; lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___f_335_; lean_object* v___x_336_; 
lean_inc_ref_n(v_x_325_, 2);
v___f_326_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__0___boxed), 3, 1);
lean_closure_set(v___f_326_, 0, v_x_325_);
lean_inc(v_q_321_);
v___f_327_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__1___boxed), 5, 3);
lean_closure_set(v___f_327_, 0, v_q_321_);
lean_closure_set(v___f_327_, 1, v_x_325_);
lean_closure_set(v___f_327_, 2, v___f_326_);
lean_inc_n(v_p_320_, 6);
v___x_328_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_320_, v_p_320_, v___f_327_);
lean_inc_ref(v___x_328_);
v_s_329_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v_s_329_, 0, v___x_328_);
v___x_330_ = lean_box_float(v_b_323_);
v___x_331_ = lean_box_float(v_c_324_);
v___f_332_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__3___boxed), 7, 5);
lean_closure_set(v___f_332_, 0, v___x_328_);
lean_closure_set(v___f_332_, 1, v___x_330_);
lean_closure_set(v___f_332_, 2, v_p_320_);
lean_closure_set(v___f_332_, 3, v___x_331_);
lean_closure_set(v___f_332_, 4, v_s_329_);
v___x_333_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_320_, v_p_320_, v___f_332_);
v___x_334_ = lean_box_float(v_a_322_);
v___f_335_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___lam__2___boxed), 6, 4);
lean_closure_set(v___f_335_, 0, v_x_325_);
lean_closure_set(v___f_335_, 1, v___x_334_);
lean_closure_set(v___f_335_, 2, v_p_320_);
lean_closure_set(v___f_335_, 3, v___x_333_);
v___x_336_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_320_, v_q_321_, v___f_335_);
return v___x_336_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7___boxed(lean_object* v_p_337_, lean_object* v_q_338_, lean_object* v_a_339_, lean_object* v_b_340_, lean_object* v_c_341_, lean_object* v_x_342_){
_start:
{
double v_a_boxed_343_; double v_b_boxed_344_; double v_c_boxed_345_; lean_object* v_res_346_; 
v_a_boxed_343_ = lean_unbox_float(v_a_339_);
lean_dec_ref(v_a_339_);
v_b_boxed_344_ = lean_unbox_float(v_b_340_);
lean_dec_ref(v_b_340_);
v_c_boxed_345_ = lean_unbox_float(v_c_341_);
lean_dec_ref(v_c_341_);
v_res_346_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7(v_p_337_, v_q_338_, v_a_boxed_343_, v_b_boxed_344_, v_c_boxed_345_, v_x_342_);
return v_res_346_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4(lean_object* v_p_347_, lean_object* v_q_348_, double v_a_349_, double v_b_350_, double v_c_351_, lean_object* v_x_352_, lean_object* v_x_353_){
_start:
{
lean_object* v_zero_354_; uint8_t v_isZero_355_; 
v_zero_354_ = lean_unsigned_to_nat(0u);
v_isZero_355_ = lean_nat_dec_eq(v_x_352_, v_zero_354_);
if (v_isZero_355_ == 1)
{
lean_dec(v_x_352_);
lean_dec(v_q_348_);
lean_dec(v_p_347_);
return v_x_353_;
}
else
{
lean_object* v___f_356_; lean_object* v_one_357_; lean_object* v_n_358_; lean_object* v___x_359_; 
v___f_356_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___lam__0___boxed), 3, 1);
lean_closure_set(v___f_356_, 0, v_x_353_);
v_one_357_ = lean_unsigned_to_nat(1u);
v_n_358_ = lean_nat_sub(v_x_352_, v_one_357_);
lean_dec(v_x_352_);
lean_inc(v_q_348_);
lean_inc(v_p_347_);
v___x_359_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7(v_p_347_, v_q_348_, v_a_349_, v_b_350_, v_c_351_, v___f_356_);
v_x_352_ = v_n_358_;
v_x_353_ = v___x_359_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4___boxed(lean_object* v_p_361_, lean_object* v_q_362_, lean_object* v_a_363_, lean_object* v_b_364_, lean_object* v_c_365_, lean_object* v_x_366_, lean_object* v_x_367_){
_start:
{
double v_a_boxed_368_; double v_b_boxed_369_; double v_c_boxed_370_; lean_object* v_res_371_; 
v_a_boxed_368_ = lean_unbox_float(v_a_363_);
lean_dec_ref(v_a_363_);
v_b_boxed_369_ = lean_unbox_float(v_b_364_);
lean_dec_ref(v_b_364_);
v_c_boxed_370_ = lean_unbox_float(v_c_365_);
lean_dec_ref(v_c_365_);
v_res_371_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4(v_p_361_, v_q_362_, v_a_boxed_368_, v_b_boxed_369_, v_c_boxed_370_, v_x_366_, v_x_367_);
return v_res_371_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3(lean_object* v_m_372_, lean_object* v_n_373_, lean_object* v_steps_374_, double v_eps_375_, lean_object* v_g_376_){
_start:
{
double v___x_377_; double v_d_378_; lean_object* v___x_379_; lean_object* v___f_380_; uint8_t v___x_381_; lean_object* v___x_382_; 
lean_inc_ref(v_g_376_);
lean_inc_n(v_n_373_, 2);
lean_inc_n(v_m_372_, 2);
v___x_377_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__3(v_m_372_, v_n_373_, v_g_376_);
v_d_378_ = lean_float_add(v___x_377_, v_eps_375_);
v___x_379_ = lean_box_float(v_d_378_);
v___f_380_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__0___boxed), 4, 2);
lean_closure_set(v___f_380_, 0, v_g_376_);
lean_closure_set(v___f_380_, 1, v___x_379_);
v___x_381_ = lean_nat_dec_lt(v_n_373_, v_m_372_);
v___x_382_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_372_, v_n_373_, v___f_380_);
if (v___x_381_ == 0)
{
lean_object* v_x_383_; double v___x_384_; double v___x_385_; double v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; 
v_x_383_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v_x_383_, 0, v___x_382_);
v___x_384_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0;
v___x_385_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1;
v___x_386_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2;
lean_inc(v_n_373_);
lean_inc(v_m_372_);
v___x_387_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_372_, v_n_373_, v_x_383_);
v___x_388_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4(v_m_372_, v_n_373_, v___x_384_, v___x_385_, v___x_386_, v_steps_374_, v___x_387_);
return v___x_388_;
}
else
{
lean_object* v___f_389_; double v___x_390_; double v___x_391_; double v___x_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___f_395_; lean_object* v___x_396_; 
v___f_389_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2___boxed), 3, 1);
lean_closure_set(v___f_389_, 0, v___x_382_);
v___x_390_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0;
v___x_391_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1;
v___x_392_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2;
lean_inc_n(v_m_372_, 2);
lean_inc_n(v_n_373_, 2);
v___x_393_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_n_373_, v_m_372_, v___f_389_);
v___x_394_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4(v_n_373_, v_m_372_, v___x_390_, v___x_391_, v___x_392_, v_steps_374_, v___x_393_);
v___f_395_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___lam__2___boxed), 3, 1);
lean_closure_set(v___f_395_, 0, v___x_394_);
v___x_396_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_372_, v_n_373_, v___f_395_);
return v___x_396_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3___boxed(lean_object* v_m_397_, lean_object* v_n_398_, lean_object* v_steps_399_, lean_object* v_eps_400_, lean_object* v_g_401_){
_start:
{
double v_eps_boxed_402_; lean_object* v_res_403_; 
v_eps_boxed_402_ = lean_unbox_float(v_eps_400_);
lean_dec_ref(v_eps_400_);
v_res_403_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3(v_m_397_, v_n_398_, v_steps_399_, v_eps_boxed_402_, v_g_401_);
return v_res_403_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__4___boxed__const__1(void){
_start:
{
double v___x_408_; lean_object* v___x_409_; 
v___x_408_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2;
v___x_409_ = lean_box_float(v___x_408_);
return v___x_409_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__4(void){
_start:
{
lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; 
v___x_410_ = lean_box(0);
v___x_411_ = lp_TensorEngine_run___closed__4___boxed__const__1;
v___x_412_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_412_, 0, v___x_411_);
lean_ctor_set(v___x_412_, 1, v___x_410_);
return v___x_412_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__5___boxed__const__1(void){
_start:
{
double v___x_413_; lean_object* v___x_414_; 
v___x_413_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1;
v___x_414_ = lean_box_float(v___x_413_);
return v___x_414_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__5(void){
_start:
{
lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; 
v___x_415_ = lean_obj_once(&lp_TensorEngine_run___closed__4, &lp_TensorEngine_run___closed__4_once, _init_lp_TensorEngine_run___closed__4);
v___x_416_ = lp_TensorEngine_run___closed__5___boxed__const__1;
v___x_417_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_417_, 0, v___x_416_);
lean_ctor_set(v___x_417_, 1, v___x_415_);
return v___x_417_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__6___boxed__const__1(void){
_start:
{
double v___x_418_; lean_object* v___x_419_; 
v___x_418_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0;
v___x_419_ = lean_box_float(v___x_418_);
return v___x_419_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__6(void){
_start:
{
lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; 
v___x_420_ = lean_obj_once(&lp_TensorEngine_run___closed__5, &lp_TensorEngine_run___closed__5_once, _init_lp_TensorEngine_run___closed__5);
v___x_421_ = lp_TensorEngine_run___closed__6___boxed__const__1;
v___x_422_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_422_, 0, v___x_421_);
lean_ctor_set(v___x_422_, 1, v___x_420_);
return v___x_422_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_423_, lean_object* v_a_424_){
_start:
{
lean_object* v___x_425_; uint8_t v___x_426_; 
v___x_425_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_426_ = lean_string_dec_eq(v_x_423_, v___x_425_);
if (v___x_426_ == 0)
{
lean_object* v___x_427_; uint8_t v___x_428_; 
v___x_427_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_428_ = lean_string_dec_eq(v_x_423_, v___x_427_);
if (v___x_428_ == 0)
{
lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; 
lean_dec(v_a_424_);
v___x_429_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_430_ = lean_string_append(v___x_429_, v_x_423_);
v___x_431_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_432_ = lean_string_append(v___x_430_, v___x_431_);
v___x_433_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_433_, 0, v___x_432_);
return v___x_433_;
}
else
{
lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; 
v___x_434_ = lean_obj_once(&lp_TensorEngine_run___closed__6, &lp_TensorEngine_run___closed__6_once, _init_lp_TensorEngine_run___closed__6);
v___x_435_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_435_, 0, v___x_434_);
lean_ctor_set(v___x_435_, 1, v_a_424_);
v___x_436_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_436_, 0, v___x_435_);
return v___x_436_;
}
}
else
{
lean_object* v___x_437_; 
v___x_437_ = lp_TensorEngine_PrimCheck_nat(v_a_424_);
if (lean_obj_tag(v___x_437_) == 0)
{
lean_object* v_a_438_; lean_object* v___x_440_; uint8_t v_isShared_441_; uint8_t v_isSharedCheck_445_; 
v_a_438_ = lean_ctor_get(v___x_437_, 0);
v_isSharedCheck_445_ = !lean_is_exclusive(v___x_437_);
if (v_isSharedCheck_445_ == 0)
{
v___x_440_ = v___x_437_;
v_isShared_441_ = v_isSharedCheck_445_;
goto v_resetjp_439_;
}
else
{
lean_inc(v_a_438_);
lean_dec(v___x_437_);
v___x_440_ = lean_box(0);
v_isShared_441_ = v_isSharedCheck_445_;
goto v_resetjp_439_;
}
v_resetjp_439_:
{
lean_object* v___x_443_; 
if (v_isShared_441_ == 0)
{
v___x_443_ = v___x_440_;
goto v_reusejp_442_;
}
else
{
lean_object* v_reuseFailAlloc_444_; 
v_reuseFailAlloc_444_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_444_, 0, v_a_438_);
v___x_443_ = v_reuseFailAlloc_444_;
goto v_reusejp_442_;
}
v_reusejp_442_:
{
return v___x_443_;
}
}
}
else
{
lean_object* v_a_446_; lean_object* v_fst_447_; lean_object* v_snd_448_; lean_object* v___x_449_; 
v_a_446_ = lean_ctor_get(v___x_437_, 0);
lean_inc(v_a_446_);
lean_dec_ref_known(v___x_437_, 1);
v_fst_447_ = lean_ctor_get(v_a_446_, 0);
lean_inc(v_fst_447_);
v_snd_448_ = lean_ctor_get(v_a_446_, 1);
lean_inc(v_snd_448_);
lean_dec(v_a_446_);
v___x_449_ = lp_TensorEngine_PrimCheck_nat(v_snd_448_);
if (lean_obj_tag(v___x_449_) == 0)
{
lean_object* v_a_450_; lean_object* v___x_452_; uint8_t v_isShared_453_; uint8_t v_isSharedCheck_457_; 
lean_dec(v_fst_447_);
v_a_450_ = lean_ctor_get(v___x_449_, 0);
v_isSharedCheck_457_ = !lean_is_exclusive(v___x_449_);
if (v_isSharedCheck_457_ == 0)
{
v___x_452_ = v___x_449_;
v_isShared_453_ = v_isSharedCheck_457_;
goto v_resetjp_451_;
}
else
{
lean_inc(v_a_450_);
lean_dec(v___x_449_);
v___x_452_ = lean_box(0);
v_isShared_453_ = v_isSharedCheck_457_;
goto v_resetjp_451_;
}
v_resetjp_451_:
{
lean_object* v___x_455_; 
if (v_isShared_453_ == 0)
{
v___x_455_ = v___x_452_;
goto v_reusejp_454_;
}
else
{
lean_object* v_reuseFailAlloc_456_; 
v_reuseFailAlloc_456_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_456_, 0, v_a_450_);
v___x_455_ = v_reuseFailAlloc_456_;
goto v_reusejp_454_;
}
v_reusejp_454_:
{
return v___x_455_;
}
}
}
else
{
lean_object* v_a_458_; lean_object* v_fst_459_; lean_object* v_snd_460_; lean_object* v___x_461_; 
v_a_458_ = lean_ctor_get(v___x_449_, 0);
lean_inc(v_a_458_);
lean_dec_ref_known(v___x_449_, 1);
v_fst_459_ = lean_ctor_get(v_a_458_, 0);
lean_inc(v_fst_459_);
v_snd_460_ = lean_ctor_get(v_a_458_, 1);
lean_inc(v_snd_460_);
lean_dec(v_a_458_);
v___x_461_ = lp_TensorEngine_PrimCheck_nat(v_snd_460_);
if (lean_obj_tag(v___x_461_) == 0)
{
lean_object* v_a_462_; lean_object* v___x_464_; uint8_t v_isShared_465_; uint8_t v_isSharedCheck_469_; 
lean_dec(v_fst_459_);
lean_dec(v_fst_447_);
v_a_462_ = lean_ctor_get(v___x_461_, 0);
v_isSharedCheck_469_ = !lean_is_exclusive(v___x_461_);
if (v_isSharedCheck_469_ == 0)
{
v___x_464_ = v___x_461_;
v_isShared_465_ = v_isSharedCheck_469_;
goto v_resetjp_463_;
}
else
{
lean_inc(v_a_462_);
lean_dec(v___x_461_);
v___x_464_ = lean_box(0);
v_isShared_465_ = v_isSharedCheck_469_;
goto v_resetjp_463_;
}
v_resetjp_463_:
{
lean_object* v___x_467_; 
if (v_isShared_465_ == 0)
{
v___x_467_ = v___x_464_;
goto v_reusejp_466_;
}
else
{
lean_object* v_reuseFailAlloc_468_; 
v_reuseFailAlloc_468_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_468_, 0, v_a_462_);
v___x_467_ = v_reuseFailAlloc_468_;
goto v_reusejp_466_;
}
v_reusejp_466_:
{
return v___x_467_;
}
}
}
else
{
lean_object* v_a_470_; lean_object* v_fst_471_; lean_object* v_snd_472_; lean_object* v___x_473_; 
v_a_470_ = lean_ctor_get(v___x_461_, 0);
lean_inc(v_a_470_);
lean_dec_ref_known(v___x_461_, 1);
v_fst_471_ = lean_ctor_get(v_a_470_, 0);
lean_inc(v_fst_471_);
v_snd_472_ = lean_ctor_get(v_a_470_, 1);
lean_inc(v_snd_472_);
lean_dec(v_a_470_);
v___x_473_ = lp_TensorEngine_PrimCheck_float(v_snd_472_);
if (lean_obj_tag(v___x_473_) == 0)
{
lean_object* v_a_474_; lean_object* v___x_476_; uint8_t v_isShared_477_; uint8_t v_isSharedCheck_481_; 
lean_dec(v_fst_471_);
lean_dec(v_fst_459_);
lean_dec(v_fst_447_);
v_a_474_ = lean_ctor_get(v___x_473_, 0);
v_isSharedCheck_481_ = !lean_is_exclusive(v___x_473_);
if (v_isSharedCheck_481_ == 0)
{
v___x_476_ = v___x_473_;
v_isShared_477_ = v_isSharedCheck_481_;
goto v_resetjp_475_;
}
else
{
lean_inc(v_a_474_);
lean_dec(v___x_473_);
v___x_476_ = lean_box(0);
v_isShared_477_ = v_isSharedCheck_481_;
goto v_resetjp_475_;
}
v_resetjp_475_:
{
lean_object* v___x_479_; 
if (v_isShared_477_ == 0)
{
v___x_479_ = v___x_476_;
goto v_reusejp_478_;
}
else
{
lean_object* v_reuseFailAlloc_480_; 
v_reuseFailAlloc_480_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_480_, 0, v_a_474_);
v___x_479_ = v_reuseFailAlloc_480_;
goto v_reusejp_478_;
}
v_reusejp_478_:
{
return v___x_479_;
}
}
}
else
{
lean_object* v_a_482_; lean_object* v_fst_483_; lean_object* v_snd_484_; lean_object* v___x_485_; 
v_a_482_ = lean_ctor_get(v___x_473_, 0);
lean_inc(v_a_482_);
lean_dec_ref_known(v___x_473_, 1);
v_fst_483_ = lean_ctor_get(v_a_482_, 0);
lean_inc(v_fst_483_);
v_snd_484_ = lean_ctor_get(v_a_482_, 1);
lean_inc(v_snd_484_);
lean_dec(v_a_482_);
lean_inc(v_fst_459_);
v___x_485_ = lp_TensorEngine_PrimCheck_matrix(v_fst_447_, v_fst_459_, v_snd_484_);
if (lean_obj_tag(v___x_485_) == 0)
{
lean_object* v_a_486_; lean_object* v___x_488_; uint8_t v_isShared_489_; uint8_t v_isSharedCheck_493_; 
lean_dec(v_fst_483_);
lean_dec(v_fst_471_);
lean_dec(v_fst_459_);
lean_dec(v_fst_447_);
v_a_486_ = lean_ctor_get(v___x_485_, 0);
v_isSharedCheck_493_ = !lean_is_exclusive(v___x_485_);
if (v_isSharedCheck_493_ == 0)
{
v___x_488_ = v___x_485_;
v_isShared_489_ = v_isSharedCheck_493_;
goto v_resetjp_487_;
}
else
{
lean_inc(v_a_486_);
lean_dec(v___x_485_);
v___x_488_ = lean_box(0);
v_isShared_489_ = v_isSharedCheck_493_;
goto v_resetjp_487_;
}
v_resetjp_487_:
{
lean_object* v___x_491_; 
if (v_isShared_489_ == 0)
{
v___x_491_ = v___x_488_;
goto v_reusejp_490_;
}
else
{
lean_object* v_reuseFailAlloc_492_; 
v_reuseFailAlloc_492_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_492_, 0, v_a_486_);
v___x_491_ = v_reuseFailAlloc_492_;
goto v_reusejp_490_;
}
v_reusejp_490_:
{
return v___x_491_;
}
}
}
else
{
lean_object* v_a_494_; lean_object* v___x_496_; uint8_t v_isShared_497_; uint8_t v_isSharedCheck_514_; 
v_a_494_ = lean_ctor_get(v___x_485_, 0);
v_isSharedCheck_514_ = !lean_is_exclusive(v___x_485_);
if (v_isSharedCheck_514_ == 0)
{
v___x_496_ = v___x_485_;
v_isShared_497_ = v_isSharedCheck_514_;
goto v_resetjp_495_;
}
else
{
lean_inc(v_a_494_);
lean_dec(v___x_485_);
v___x_496_ = lean_box(0);
v_isShared_497_ = v_isSharedCheck_514_;
goto v_resetjp_495_;
}
v_resetjp_495_:
{
lean_object* v_fst_498_; lean_object* v_snd_499_; lean_object* v___x_501_; uint8_t v_isShared_502_; uint8_t v_isSharedCheck_513_; 
v_fst_498_ = lean_ctor_get(v_a_494_, 0);
v_snd_499_ = lean_ctor_get(v_a_494_, 1);
v_isSharedCheck_513_ = !lean_is_exclusive(v_a_494_);
if (v_isSharedCheck_513_ == 0)
{
v___x_501_ = v_a_494_;
v_isShared_502_ = v_isSharedCheck_513_;
goto v_resetjp_500_;
}
else
{
lean_inc(v_snd_499_);
lean_inc(v_fst_498_);
lean_dec(v_a_494_);
v___x_501_ = lean_box(0);
v_isShared_502_ = v_isSharedCheck_513_;
goto v_resetjp_500_;
}
v_resetjp_500_:
{
double v___x_503_; lean_object* v___x_504_; lean_object* v___f_505_; lean_object* v___x_506_; lean_object* v___x_508_; 
v___x_503_ = lean_unbox_float(v_fst_483_);
lean_dec(v_fst_483_);
lean_inc(v_fst_459_);
lean_inc(v_fst_447_);
v___x_504_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3(v_fst_447_, v_fst_459_, v_fst_471_, v___x_503_, v_fst_498_);
v___f_505_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v___f_505_, 0, v___x_504_);
v___x_506_ = lp_TensorEngine_PrimCheck_flatten(v_fst_447_, v_fst_459_, v___f_505_);
if (v_isShared_502_ == 0)
{
lean_ctor_set(v___x_501_, 0, v___x_506_);
v___x_508_ = v___x_501_;
goto v_reusejp_507_;
}
else
{
lean_object* v_reuseFailAlloc_512_; 
v_reuseFailAlloc_512_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_512_, 0, v___x_506_);
lean_ctor_set(v_reuseFailAlloc_512_, 1, v_snd_499_);
v___x_508_ = v_reuseFailAlloc_512_;
goto v_reusejp_507_;
}
v_reusejp_507_:
{
lean_object* v___x_510_; 
if (v_isShared_497_ == 0)
{
lean_ctor_set(v___x_496_, 0, v___x_508_);
v___x_510_ = v___x_496_;
goto v_reusejp_509_;
}
else
{
lean_object* v_reuseFailAlloc_511_; 
v_reuseFailAlloc_511_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_511_, 0, v___x_508_);
v___x_510_ = v_reuseFailAlloc_511_;
goto v_reusejp_509_;
}
v_reusejp_509_:
{
return v___x_510_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_515_, lean_object* v_a_516_){
_start:
{
lean_object* v_res_517_; 
v_res_517_ = lp_TensorEngine_run(v_x_515_, v_a_516_);
lean_dec_ref(v_x_515_);
return v_res_517_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9(lean_object* v_p_518_, lean_object* v_q_519_, lean_object* v_r_520_, lean_object* v_A_521_, lean_object* v_B_522_, lean_object* v_i_523_, lean_object* v_j_524_){
_start:
{
double v___x_525_; 
v___x_525_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___redArg(v_q_519_, v_A_521_, v_B_522_, v_i_523_, v_j_524_);
return v___x_525_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___boxed(lean_object* v_p_526_, lean_object* v_q_527_, lean_object* v_r_528_, lean_object* v_A_529_, lean_object* v_B_530_, lean_object* v_i_531_, lean_object* v_j_532_){
_start:
{
double v_res_533_; lean_object* v_r_534_; 
v_res_533_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9(v_p_526_, v_q_527_, v_r_528_, v_A_529_, v_B_530_, v_i_531_, v_j_532_);
lean_dec(v_r_528_);
lean_dec(v_p_526_);
v_r_534_ = lean_box_float(v_res_533_);
return v_r_534_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11(lean_object* v_p_535_, lean_object* v___x_536_, double v_c_537_, lean_object* v_p_538_, lean_object* v_q_539_, lean_object* v_r_540_, lean_object* v_B_541_, lean_object* v_i_542_, lean_object* v_j_543_){
_start:
{
double v___x_544_; 
v___x_544_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___redArg(v_p_535_, v___x_536_, v_c_537_, v_q_539_, v_B_541_, v_i_542_, v_j_543_);
return v___x_544_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11___boxed(lean_object* v_p_545_, lean_object* v___x_546_, lean_object* v_c_547_, lean_object* v_p_548_, lean_object* v_q_549_, lean_object* v_r_550_, lean_object* v_B_551_, lean_object* v_i_552_, lean_object* v_j_553_){
_start:
{
double v_c_boxed_554_; double v_res_555_; lean_object* v_r_556_; 
v_c_boxed_554_ = lean_unbox_float(v_c_547_);
lean_dec_ref(v_c_547_);
v_res_555_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__11(v_p_545_, v___x_546_, v_c_boxed_554_, v_p_548_, v_q_549_, v_r_550_, v_B_551_, v_i_552_, v_j_553_);
lean_dec(v_r_550_);
lean_dec(v_p_548_);
lean_dec(v_p_545_);
v_r_556_ = lean_box_float(v_res_555_);
return v_r_556_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12(lean_object* v_p_557_, lean_object* v___x_558_, lean_object* v_p_559_, lean_object* v_q_560_, lean_object* v_r_561_, lean_object* v_B_562_, lean_object* v_i_563_, lean_object* v_j_564_){
_start:
{
double v___x_565_; 
v___x_565_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___redArg(v_p_557_, v___x_558_, v_q_560_, v_B_562_, v_i_563_, v_j_564_);
return v___x_565_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12___boxed(lean_object* v_p_566_, lean_object* v___x_567_, lean_object* v_p_568_, lean_object* v_q_569_, lean_object* v_r_570_, lean_object* v_B_571_, lean_object* v_i_572_, lean_object* v_j_573_){
_start:
{
double v_res_574_; lean_object* v_r_575_; 
v_res_574_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__9___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__3_spec__4_spec__7_spec__12(v_p_566_, v___x_567_, v_p_568_, v_q_569_, v_r_570_, v_B_571_, v_i_572_, v_j_573_);
lean_dec(v_r_570_);
lean_dec(v_p_568_);
lean_dec(v_p_566_);
v_r_575_ = lean_box_float(v_res_574_);
return v_r_575_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_578_; lean_object* v___x_579_; 
v___x_578_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_579_ = lp_TensorEngine_PrimCheck_mainWith(v___x_578_);
return v___x_579_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_580_){
_start:
{
lean_object* v_res_581_; 
v_res_581_ = _lean_main();
return v_res_581_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Updates(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Updates(uint8_t builtin) {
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
res = initialize_TensorEngine_PrimCheck_Parse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Updates(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0 = _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__0();
lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1 = _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__1();
lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2 = _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__2();
lp_TensorEngine_run___closed__4___boxed__const__1 = _init_lp_TensorEngine_run___closed__4___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__4___boxed__const__1);
lp_TensorEngine_run___closed__5___boxed__const__1 = _init_lp_TensorEngine_run___closed__5___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__5___boxed__const__1);
lp_TensorEngine_run___closed__6___boxed__const__1 = _init_lp_TensorEngine_run___closed__6___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__6___boxed__const__1);
return lean_io_result_mk_ok(lean_box(0));
}
char ** lean_setup_args(int argc, char ** argv);
#if defined(WIN32) || defined(_WIN32)
#include <windows.h>
#endif
lean_object* run_main(int argc, char ** argv) {
    return _lean_main();
}
int main(int argc, char ** argv) {
#if defined(WIN32) || defined(_WIN32)
  SetErrorMode(SEM_FAILCRITICALERRORS);
  SetConsoleOutputCP(CP_UTF8);
#endif
  lean_object* res;
  argv = lean_setup_args(argc, argv);
  res = initialize_TensorEngine_PrimCheck_Updates(1 /* builtin */);
  lean_io_mark_end_initialization();
  if (lean_io_result_is_ok(res)) {
    lean_dec_ref(res);
    lean_init_task_manager();
    res = lean_run_main(&run_main, argc, argv);
  }
  lean_finalize_task_manager();
  if (lean_io_result_is_ok(res)) {
    int ret = 0;
    lean_dec_ref(res);
    return ret;
  } else {
    lean_io_result_show_error(res);
    lean_dec_ref(res);
    return 1;
  }
}
#ifdef __cplusplus
}
#endif
