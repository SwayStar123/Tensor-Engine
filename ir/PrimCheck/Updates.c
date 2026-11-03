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
double lean_float_of_nat(lean_object*);
double pow(double, double);
double lean_float_sub(double, double);
double lean_float_mul(double, double);
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_array_fget_borrowed(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_List_finRange(lean_object*);
double lean_float_add(double, double);
double sqrt(double);
double l_Float_ofScientific(lean_object*, uint8_t, lean_object*);
double lean_float_negate(double);
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
double lean_float_div(double, double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0;
static const lean_array_object lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__1_value;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1(double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0(double, double, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1(double, double, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3(lean_object*, double, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11(lean_object*, lean_object*, double, double, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8(lean_object*, lean_object*, double, double, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5(lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "orthogonalise"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "nsConsts"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "adam"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_string_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__5___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__6___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__6;
LEAN_EXPORT lean_object* lp_TensorEngine_run___closed__7___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_run___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_run___closed__7;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
static double _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0(void){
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
static double _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2(void){
_start:
{
double v___x_5_; 
v___x_5_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2___closed__0);
return v___x_5_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0(void){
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
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1(void){
_start:
{
double v___x_10_; double v___x_11_; 
v___x_10_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__0);
v___x_11_ = lean_float_negate(v___x_10_);
return v___x_11_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3(void){
_start:
{
double v___x_12_; 
v___x_12_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3___closed__1);
return v___x_12_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0(void){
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
static double _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4(void){
_start:
{
double v___x_17_; 
v___x_17_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4___closed__0);
return v___x_17_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0(void){
_start:
{
lean_object* v___x_18_; double v___x_19_; 
v___x_18_ = lean_unsigned_to_nat(0u);
v___x_19_ = lean_float_of_nat(v___x_18_);
return v___x_19_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(lean_object* v_x_22_, lean_object* v_i_23_, lean_object* v_j_24_){
_start:
{
lean_object* v___y_26_; lean_object* v___x_32_; uint8_t v___x_33_; 
v___x_32_ = lean_array_get_size(v_x_22_);
v___x_33_ = lean_nat_dec_lt(v_i_23_, v___x_32_);
if (v___x_33_ == 0)
{
lean_object* v___x_34_; 
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__1));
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
v___x_29_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0);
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___boxed(lean_object* v_x_36_, lean_object* v_i_37_, lean_object* v_j_38_){
_start:
{
double v_res_39_; lean_object* v_r_40_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v_x_36_, v_i_37_, v_j_38_);
lean_dec(v_j_38_);
lean_dec(v_i_37_);
lean_dec_ref(v_x_36_);
v_r_40_ = lean_box_float(v_res_39_);
return v_r_40_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6(lean_object* v_p_41_, lean_object* v_q_42_, lean_object* v_x_43_, lean_object* v_i_44_, lean_object* v_j_45_){
_start:
{
double v___x_46_; 
v___x_46_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v_x_43_, v_i_44_, v_j_45_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___boxed(lean_object* v_p_47_, lean_object* v_q_48_, lean_object* v_x_49_, lean_object* v_i_50_, lean_object* v_j_51_){
_start:
{
double v_res_52_; lean_object* v_r_53_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6(v_p_47_, v_q_48_, v_x_49_, v_i_50_, v_j_51_);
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
v___x_57_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v___x_54_, v___y_55_, v___y_56_);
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
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0(lean_object* v___x_63_, double v_b2_64_, lean_object* v_g_65_, lean_object* v_k_66_){
_start:
{
double v___x_67_; double v___x_68_; lean_object* v___x_69_; double v___x_70_; double v___x_71_; double v___x_72_; double v___x_73_; 
v___x_67_ = lean_float_of_nat(v___x_63_);
v___x_68_ = lean_float_sub(v___x_67_, v_b2_64_);
v___x_69_ = lean_apply_1(v_g_65_, v_k_66_);
v___x_70_ = lean_unbox_float(v___x_69_);
v___x_71_ = lean_float_mul(v___x_68_, v___x_70_);
v___x_72_ = lean_unbox_float(v___x_69_);
lean_dec_ref(v___x_69_);
v___x_73_ = lean_float_mul(v___x_71_, v___x_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0___boxed(lean_object* v___x_74_, lean_object* v_b2_75_, lean_object* v_g_76_, lean_object* v_k_77_){
_start:
{
double v_b2_boxed_78_; double v_res_79_; lean_object* v_r_80_; 
v_b2_boxed_78_ = lean_unbox_float(v_b2_75_);
lean_dec_ref(v_b2_75_);
v_res_79_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0(v___x_74_, v_b2_boxed_78_, v_g_76_, v_k_77_);
v_r_80_ = lean_box_float(v_res_79_);
return v_r_80_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0(void){
_start:
{
lean_object* v___x_81_; double v___x_82_; 
v___x_81_ = lean_unsigned_to_nat(1u);
v___x_82_ = lean_float_of_nat(v___x_81_);
return v___x_82_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1(double v_b_83_, lean_object* v_t_84_){
_start:
{
double v___x_85_; double v___x_86_; double v___x_87_; double v___x_88_; 
v___x_85_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___closed__0);
v___x_86_ = lean_float_of_nat(v_t_84_);
v___x_87_ = pow(v_b_83_, v___x_86_);
v___x_88_ = lean_float_sub(v___x_85_, v___x_87_);
return v___x_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1___boxed(lean_object* v_b_89_, lean_object* v_t_90_){
_start:
{
double v_b_boxed_91_; double v_res_92_; lean_object* v_r_93_; 
v_b_boxed_91_ = lean_unbox_float(v_b_89_);
lean_dec_ref(v_b_89_);
v_res_92_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1(v_b_boxed_91_, v_t_90_);
v_r_93_ = lean_box_float(v_res_92_);
return v_r_93_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(double v_b_94_, lean_object* v_inc_95_, lean_object* v_x_96_){
_start:
{
lean_object* v_zero_97_; uint8_t v_isZero_98_; 
v_zero_97_ = lean_unsigned_to_nat(0u);
v_isZero_98_ = lean_nat_dec_eq(v_x_96_, v_zero_97_);
if (v_isZero_98_ == 1)
{
double v___x_99_; 
lean_dec_ref(v_inc_95_);
v___x_99_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0);
return v___x_99_;
}
else
{
lean_object* v_one_100_; lean_object* v_n_101_; double v___x_102_; double v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; double v___x_106_; double v___x_107_; 
v_one_100_ = lean_unsigned_to_nat(1u);
v_n_101_ = lean_nat_sub(v_x_96_, v_one_100_);
lean_inc_ref(v_inc_95_);
v___x_102_ = lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(v_b_94_, v_inc_95_, v_n_101_);
v___x_103_ = lean_float_mul(v_b_94_, v___x_102_);
v___x_104_ = lean_nat_add(v_n_101_, v_one_100_);
lean_dec(v_n_101_);
v___x_105_ = lean_apply_1(v_inc_95_, v___x_104_);
v___x_106_ = lean_unbox_float(v___x_105_);
lean_dec_ref(v___x_105_);
v___x_107_ = lean_float_add(v___x_103_, v___x_106_);
return v___x_107_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0___boxed(lean_object* v_b_108_, lean_object* v_inc_109_, lean_object* v_x_110_){
_start:
{
double v_b_boxed_111_; double v_res_112_; lean_object* v_r_113_; 
v_b_boxed_111_ = lean_unbox_float(v_b_108_);
lean_dec_ref(v_b_108_);
v_res_112_ = lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(v_b_boxed_111_, v_inc_109_, v_x_110_);
lean_dec(v_x_110_);
v_r_113_ = lean_box_float(v_res_112_);
return v_r_113_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1(lean_object* v___x_114_, double v_b1_115_, lean_object* v_g_116_, lean_object* v_k_117_){
_start:
{
double v___x_118_; double v___x_119_; lean_object* v___x_120_; double v___x_121_; double v___x_122_; 
v___x_118_ = lean_float_of_nat(v___x_114_);
v___x_119_ = lean_float_sub(v___x_118_, v_b1_115_);
v___x_120_ = lean_apply_1(v_g_116_, v_k_117_);
v___x_121_ = lean_unbox_float(v___x_120_);
lean_dec_ref(v___x_120_);
v___x_122_ = lean_float_mul(v___x_119_, v___x_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1___boxed(lean_object* v___x_123_, lean_object* v_b1_124_, lean_object* v_g_125_, lean_object* v_k_126_){
_start:
{
double v_b1_boxed_127_; double v_res_128_; lean_object* v_r_129_; 
v_b1_boxed_127_ = lean_unbox_float(v_b1_124_);
lean_dec_ref(v_b1_124_);
v_res_128_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1(v___x_123_, v_b1_boxed_127_, v_g_125_, v_k_126_);
v_r_129_ = lean_box_float(v_res_128_);
return v_r_129_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0(double v_b1_130_, double v_b2_131_, double v_eps_132_, lean_object* v_g_133_, lean_object* v_t_134_){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___f_137_; lean_object* v___x_138_; lean_object* v___f_139_; double v___x_140_; double v___x_141_; double v___x_142_; double v___x_143_; double v___x_144_; double v___x_145_; double v___x_146_; double v___x_147_; double v___x_148_; 
v___x_135_ = lean_unsigned_to_nat(1u);
v___x_136_ = lean_box_float(v_b2_131_);
lean_inc_ref(v_g_133_);
v___f_137_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__0___boxed), 4, 3);
lean_closure_set(v___f_137_, 0, v___x_135_);
lean_closure_set(v___f_137_, 1, v___x_136_);
lean_closure_set(v___f_137_, 2, v_g_133_);
v___x_138_ = lean_box_float(v_b1_130_);
v___f_139_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___lam__1___boxed), 4, 3);
lean_closure_set(v___f_139_, 0, v___x_135_);
lean_closure_set(v___f_139_, 1, v___x_138_);
lean_closure_set(v___f_139_, 2, v_g_133_);
v___x_140_ = lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(v_b1_130_, v___f_139_, v_t_134_);
lean_inc(v_t_134_);
v___x_141_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1(v_b1_130_, v_t_134_);
v___x_142_ = lean_float_div(v___x_140_, v___x_141_);
v___x_143_ = lp_TensorEngine_TensorEngine_Ops_adamEma___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__0(v_b2_131_, v___f_137_, v_t_134_);
v___x_144_ = lp_TensorEngine_TensorEngine_Ops_biasCorrection___at___00TensorEngine_Ops_adamUpdate___at___00run_spec__0_spec__1(v_b2_131_, v_t_134_);
v___x_145_ = lean_float_div(v___x_143_, v___x_144_);
v___x_146_ = sqrt(v___x_145_);
v___x_147_ = lean_float_add(v___x_146_, v_eps_132_);
v___x_148_ = lean_float_div(v___x_142_, v___x_147_);
return v___x_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0___boxed(lean_object* v_b1_149_, lean_object* v_b2_150_, lean_object* v_eps_151_, lean_object* v_g_152_, lean_object* v_t_153_){
_start:
{
double v_b1_boxed_154_; double v_b2_boxed_155_; double v_eps_boxed_156_; double v_res_157_; lean_object* v_r_158_; 
v_b1_boxed_154_ = lean_unbox_float(v_b1_149_);
lean_dec_ref(v_b1_149_);
v_b2_boxed_155_ = lean_unbox_float(v_b2_150_);
lean_dec_ref(v_b2_150_);
v_eps_boxed_156_ = lean_unbox_float(v_eps_151_);
lean_dec_ref(v_eps_151_);
v_res_157_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0(v_b1_boxed_154_, v_b2_boxed_155_, v_eps_boxed_156_, v_g_152_, v_t_153_);
v_r_158_ = lean_box_float(v_res_157_);
return v_r_158_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0(lean_object* v_fst_159_, lean_object* v_fst_160_, lean_object* v_t_161_){
_start:
{
lean_object* v___x_164_; uint8_t v___x_165_; 
v___x_164_ = lean_unsigned_to_nat(1u);
v___x_165_ = lean_nat_dec_le(v___x_164_, v_t_161_);
if (v___x_165_ == 0)
{
lean_dec_ref(v_fst_160_);
goto v___jp_162_;
}
else
{
lean_object* v___x_166_; uint8_t v___x_167_; 
v___x_166_ = lean_nat_sub(v_t_161_, v___x_164_);
v___x_167_ = lean_nat_dec_lt(v___x_166_, v_fst_159_);
if (v___x_167_ == 0)
{
lean_dec(v___x_166_);
lean_dec_ref(v_fst_160_);
goto v___jp_162_;
}
else
{
lean_object* v___x_168_; double v___x_169_; 
v___x_168_ = lean_apply_1(v_fst_160_, v___x_166_);
v___x_169_ = lean_unbox_float(v___x_168_);
lean_dec_ref(v___x_168_);
return v___x_169_;
}
}
v___jp_162_:
{
double v___x_163_; 
v___x_163_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0);
return v___x_163_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0___boxed(lean_object* v_fst_170_, lean_object* v_fst_171_, lean_object* v_t_172_){
_start:
{
double v_res_173_; lean_object* v_r_174_; 
v_res_173_ = lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0(v_fst_170_, v_fst_171_, v_t_172_);
lean_dec(v_t_172_);
lean_dec(v_fst_170_);
v_r_174_ = lean_box_float(v_res_173_);
return v_r_174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1(double v_fst_175_, double v_fst_176_, double v_fst_177_, lean_object* v_fst_178_, lean_object* v_fst_179_, lean_object* v_a_180_, lean_object* v_a_181_){
_start:
{
if (lean_obj_tag(v_a_180_) == 0)
{
lean_object* v___x_182_; 
lean_dec_ref(v_fst_179_);
lean_dec(v_fst_178_);
v___x_182_ = l_List_reverse___redArg(v_a_181_);
return v___x_182_;
}
else
{
lean_object* v_head_183_; lean_object* v_tail_184_; lean_object* v___x_186_; uint8_t v_isShared_187_; uint8_t v_isSharedCheck_197_; 
v_head_183_ = lean_ctor_get(v_a_180_, 0);
v_tail_184_ = lean_ctor_get(v_a_180_, 1);
v_isSharedCheck_197_ = !lean_is_exclusive(v_a_180_);
if (v_isSharedCheck_197_ == 0)
{
v___x_186_ = v_a_180_;
v_isShared_187_ = v_isSharedCheck_197_;
goto v_resetjp_185_;
}
else
{
lean_inc(v_tail_184_);
lean_inc(v_head_183_);
lean_dec(v_a_180_);
v___x_186_ = lean_box(0);
v_isShared_187_ = v_isSharedCheck_197_;
goto v_resetjp_185_;
}
v_resetjp_185_:
{
lean_object* v___f_188_; lean_object* v___x_189_; lean_object* v___x_190_; double v___x_191_; lean_object* v___x_192_; lean_object* v___x_194_; 
lean_inc_ref(v_fst_179_);
lean_inc(v_fst_178_);
v___f_188_ = lean_alloc_closure((void*)(lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___lam__0___boxed), 3, 2);
lean_closure_set(v___f_188_, 0, v_fst_178_);
lean_closure_set(v___f_188_, 1, v_fst_179_);
v___x_189_ = lean_unsigned_to_nat(1u);
v___x_190_ = lean_nat_add(v_head_183_, v___x_189_);
lean_dec(v_head_183_);
v___x_191_ = lp_TensorEngine_TensorEngine_Ops_adamUpdate___at___00run_spec__0(v_fst_175_, v_fst_176_, v_fst_177_, v___f_188_, v___x_190_);
v___x_192_ = lean_box_float(v___x_191_);
if (v_isShared_187_ == 0)
{
lean_ctor_set(v___x_186_, 1, v_a_181_);
lean_ctor_set(v___x_186_, 0, v___x_192_);
v___x_194_ = v___x_186_;
goto v_reusejp_193_;
}
else
{
lean_object* v_reuseFailAlloc_196_; 
v_reuseFailAlloc_196_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_196_, 0, v___x_192_);
lean_ctor_set(v_reuseFailAlloc_196_, 1, v_a_181_);
v___x_194_ = v_reuseFailAlloc_196_;
goto v_reusejp_193_;
}
v_reusejp_193_:
{
v_a_180_ = v_tail_184_;
v_a_181_ = v___x_194_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00run_spec__1___boxed(lean_object* v_fst_198_, lean_object* v_fst_199_, lean_object* v_fst_200_, lean_object* v_fst_201_, lean_object* v_fst_202_, lean_object* v_a_203_, lean_object* v_a_204_){
_start:
{
double v_fst_3638__boxed_205_; double v_fst_3639__boxed_206_; double v_fst_3640__boxed_207_; lean_object* v_res_208_; 
v_fst_3638__boxed_205_ = lean_unbox_float(v_fst_198_);
lean_dec_ref(v_fst_198_);
v_fst_3639__boxed_206_ = lean_unbox_float(v_fst_199_);
lean_dec_ref(v_fst_199_);
v_fst_3640__boxed_207_ = lean_unbox_float(v_fst_200_);
lean_dec_ref(v_fst_200_);
v_res_208_ = lp_TensorEngine_List_mapTR_loop___at___00run_spec__1(v_fst_3638__boxed_205_, v_fst_3639__boxed_206_, v_fst_3640__boxed_207_, v_fst_201_, v_fst_202_, v_a_203_, v_a_204_);
return v_res_208_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0(lean_object* v_g_209_, double v_d_210_, lean_object* v_i_211_, lean_object* v_j_212_){
_start:
{
lean_object* v___x_213_; double v___x_214_; double v___x_215_; 
v___x_213_ = lean_apply_2(v_g_209_, v_i_211_, v_j_212_);
v___x_214_ = lean_unbox_float(v___x_213_);
lean_dec_ref(v___x_213_);
v___x_215_ = lean_float_div(v___x_214_, v_d_210_);
return v___x_215_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0___boxed(lean_object* v_g_216_, lean_object* v_d_217_, lean_object* v_i_218_, lean_object* v_j_219_){
_start:
{
double v_d_boxed_220_; double v_res_221_; lean_object* v_r_222_; 
v_d_boxed_220_ = lean_unbox_float(v_d_217_);
lean_dec_ref(v_d_217_);
v_res_221_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0(v_g_216_, v_d_boxed_220_, v_i_218_, v_j_219_);
v_r_222_ = lean_box_float(v_res_221_);
return v_r_222_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10(lean_object* v_f_223_, double v_x_224_, lean_object* v_x_225_){
_start:
{
if (lean_obj_tag(v_x_225_) == 0)
{
lean_dec_ref(v_f_223_);
return v_x_224_;
}
else
{
lean_object* v_head_226_; lean_object* v_tail_227_; lean_object* v___x_228_; double v___x_229_; double v___x_230_; 
v_head_226_ = lean_ctor_get(v_x_225_, 0);
lean_inc(v_head_226_);
v_tail_227_ = lean_ctor_get(v_x_225_, 1);
lean_inc(v_tail_227_);
lean_dec_ref_known(v_x_225_, 2);
lean_inc_ref(v_f_223_);
v___x_228_ = lean_apply_1(v_f_223_, v_head_226_);
v___x_229_ = lean_unbox_float(v___x_228_);
lean_dec_ref(v___x_228_);
v___x_230_ = lean_float_add(v_x_224_, v___x_229_);
v_x_224_ = v___x_230_;
v_x_225_ = v_tail_227_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10___boxed(lean_object* v_f_232_, lean_object* v_x_233_, lean_object* v_x_234_){
_start:
{
double v_x_3697__boxed_235_; double v_res_236_; lean_object* v_r_237_; 
v_x_3697__boxed_235_ = lean_unbox_float(v_x_233_);
lean_dec_ref(v_x_233_);
v_res_236_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10(v_f_232_, v_x_3697__boxed_235_, v_x_234_);
v_r_237_ = lean_box_float(v_res_236_);
return v_r_237_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(lean_object* v_n_238_, lean_object* v_f_239_){
_start:
{
double v___x_240_; lean_object* v___x_241_; double v___x_242_; 
v___x_240_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0, &lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg___closed__0);
v___x_241_ = l_List_finRange(v_n_238_);
v___x_242_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9_spec__10(v_f_239_, v___x_240_, v___x_241_);
return v___x_242_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9___boxed(lean_object* v_n_243_, lean_object* v_f_244_){
_start:
{
double v_res_245_; lean_object* v_r_246_; 
v_res_245_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_n_243_, v_f_244_);
v_r_246_ = lean_box_float(v_res_245_);
return v_r_246_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0(lean_object* v_g_247_, lean_object* v_i_248_, lean_object* v_j_249_){
_start:
{
lean_object* v___x_250_; double v___x_251_; double v___x_252_; double v___x_253_; 
v___x_250_ = lean_apply_2(v_g_247_, v_i_248_, v_j_249_);
v___x_251_ = lean_unbox_float(v___x_250_);
v___x_252_ = lean_unbox_float(v___x_250_);
lean_dec_ref(v___x_250_);
v___x_253_ = lean_float_mul(v___x_251_, v___x_252_);
return v___x_253_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0___boxed(lean_object* v_g_254_, lean_object* v_i_255_, lean_object* v_j_256_){
_start:
{
double v_res_257_; lean_object* v_r_258_; 
v_res_257_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0(v_g_254_, v_i_255_, v_j_256_);
v_r_258_ = lean_box_float(v_res_257_);
return v_r_258_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1(lean_object* v_g_259_, lean_object* v_q_260_, lean_object* v_i_261_){
_start:
{
lean_object* v___f_262_; double v___x_263_; 
v___f_262_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__0___boxed), 3, 2);
lean_closure_set(v___f_262_, 0, v_g_259_);
lean_closure_set(v___f_262_, 1, v_i_261_);
v___x_263_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_q_260_, v___f_262_);
return v___x_263_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1___boxed(lean_object* v_g_264_, lean_object* v_q_265_, lean_object* v_i_266_){
_start:
{
double v_res_267_; lean_object* v_r_268_; 
v_res_267_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1(v_g_264_, v_q_265_, v_i_266_);
v_r_268_ = lean_box_float(v_res_267_);
return v_r_268_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7(lean_object* v_p_269_, lean_object* v_q_270_, lean_object* v_g_271_){
_start:
{
lean_object* v___f_272_; double v___x_273_; double v___x_274_; 
v___f_272_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___lam__1___boxed), 3, 2);
lean_closure_set(v___f_272_, 0, v_g_271_);
lean_closure_set(v___f_272_, 1, v_q_270_);
v___x_273_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_p_269_, v___f_272_);
v___x_274_ = sqrt(v___x_273_);
return v___x_274_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7___boxed(lean_object* v_p_275_, lean_object* v_q_276_, lean_object* v_g_277_){
_start:
{
double v_res_278_; lean_object* v_r_279_; 
v_res_278_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7(v_p_275_, v_q_276_, v_g_277_);
v_r_279_ = lean_box_float(v_res_278_);
return v_r_279_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0(lean_object* v_x_280_, lean_object* v___y_281_, lean_object* v___y_282_){
_start:
{
double v___x_283_; 
v___x_283_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v_x_280_, v___y_281_, v___y_282_);
return v___x_283_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0___boxed(lean_object* v_x_284_, lean_object* v___y_285_, lean_object* v___y_286_){
_start:
{
double v_res_287_; lean_object* v_r_288_; 
v_res_287_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0(v_x_284_, v___y_285_, v___y_286_);
lean_dec(v___y_286_);
lean_dec(v___y_285_);
lean_dec_ref(v_x_284_);
v_r_288_ = lean_box_float(v_res_287_);
return v_r_288_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0(lean_object* v_A_289_, lean_object* v_i_290_, lean_object* v_B_291_, lean_object* v_j_292_, lean_object* v_k_293_){
_start:
{
lean_object* v___x_294_; lean_object* v___x_295_; double v___x_296_; double v___x_297_; double v___x_298_; 
lean_inc(v_k_293_);
v___x_294_ = lean_apply_2(v_A_289_, v_i_290_, v_k_293_);
v___x_295_ = lean_apply_2(v_B_291_, v_k_293_, v_j_292_);
v___x_296_ = lean_unbox_float(v___x_294_);
lean_dec_ref(v___x_294_);
v___x_297_ = lean_unbox_float(v___x_295_);
lean_dec_ref(v___x_295_);
v___x_298_ = lean_float_mul(v___x_296_, v___x_297_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0___boxed(lean_object* v_A_299_, lean_object* v_i_300_, lean_object* v_B_301_, lean_object* v_j_302_, lean_object* v_k_303_){
_start:
{
double v_res_304_; lean_object* v_r_305_; 
v_res_304_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0(v_A_299_, v_i_300_, v_B_301_, v_j_302_, v_k_303_);
v_r_305_ = lean_box_float(v_res_304_);
return v_r_305_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg(lean_object* v_q_306_, lean_object* v_A_307_, lean_object* v_B_308_, lean_object* v_i_309_, lean_object* v_j_310_){
_start:
{
lean_object* v___f_311_; double v___x_312_; 
v___f_311_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_311_, 0, v_A_307_);
lean_closure_set(v___f_311_, 1, v_i_309_);
lean_closure_set(v___f_311_, 2, v_B_308_);
lean_closure_set(v___f_311_, 3, v_j_310_);
v___x_312_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_q_306_, v___f_311_);
return v___x_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg___boxed(lean_object* v_q_313_, lean_object* v_A_314_, lean_object* v_B_315_, lean_object* v_i_316_, lean_object* v_j_317_){
_start:
{
double v_res_318_; lean_object* v_r_319_; 
v_res_318_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg(v_q_313_, v_A_314_, v_B_315_, v_i_316_, v_j_317_);
v_r_319_ = lean_box_float(v_res_318_);
return v_r_319_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1(lean_object* v_q_320_, lean_object* v_x_321_, lean_object* v___f_322_, lean_object* v___y_323_, lean_object* v___y_324_){
_start:
{
double v___x_325_; 
v___x_325_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg(v_q_320_, v_x_321_, v___f_322_, v___y_323_, v___y_324_);
return v___x_325_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1___boxed(lean_object* v_q_326_, lean_object* v_x_327_, lean_object* v___f_328_, lean_object* v___y_329_, lean_object* v___y_330_){
_start:
{
double v_res_331_; lean_object* v_r_332_; 
v_res_331_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1(v_q_326_, v_x_327_, v___f_328_, v___y_329_, v___y_330_);
v_r_332_ = lean_box_float(v_res_331_);
return v_r_332_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0(lean_object* v_x_333_, lean_object* v___y_334_, lean_object* v___y_335_){
_start:
{
lean_object* v___x_336_; double v___x_337_; 
v___x_336_ = lean_apply_2(v_x_333_, v___y_335_, v___y_334_);
v___x_337_ = lean_unbox_float(v___x_336_);
lean_dec_ref(v___x_336_);
return v___x_337_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0___boxed(lean_object* v_x_338_, lean_object* v___y_339_, lean_object* v___y_340_){
_start:
{
double v_res_341_; lean_object* v_r_342_; 
v_res_341_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0(v_x_338_, v___y_339_, v___y_340_);
v_r_342_ = lean_box_float(v_res_341_);
return v_r_342_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0(lean_object* v___x_343_, lean_object* v_i_344_, lean_object* v_B_345_, lean_object* v_j_346_, lean_object* v_k_347_){
_start:
{
double v___x_348_; lean_object* v___x_349_; double v___x_350_; double v___x_351_; 
v___x_348_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v___x_343_, v_i_344_, v_k_347_);
v___x_349_ = lean_apply_2(v_B_345_, v_k_347_, v_j_346_);
v___x_350_ = lean_unbox_float(v___x_349_);
lean_dec_ref(v___x_349_);
v___x_351_ = lean_float_mul(v___x_348_, v___x_350_);
return v___x_351_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0___boxed(lean_object* v___x_352_, lean_object* v_i_353_, lean_object* v_B_354_, lean_object* v_j_355_, lean_object* v_k_356_){
_start:
{
double v_res_357_; lean_object* v_r_358_; 
v_res_357_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0(v___x_352_, v_i_353_, v_B_354_, v_j_355_, v_k_356_);
lean_dec(v_i_353_);
lean_dec_ref(v___x_352_);
v_r_358_ = lean_box_float(v_res_357_);
return v_r_358_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg(lean_object* v_p_359_, lean_object* v___x_360_, lean_object* v_q_361_, lean_object* v_B_362_, lean_object* v_i_363_, lean_object* v_j_364_){
_start:
{
lean_object* v___f_365_; double v___x_366_; 
v___f_365_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_365_, 0, v___x_360_);
lean_closure_set(v___f_365_, 1, v_i_363_);
lean_closure_set(v___f_365_, 2, v_B_362_);
lean_closure_set(v___f_365_, 3, v_j_364_);
v___x_366_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_q_361_, v___f_365_);
return v___x_366_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg___boxed(lean_object* v_p_367_, lean_object* v___x_368_, lean_object* v_q_369_, lean_object* v_B_370_, lean_object* v_i_371_, lean_object* v_j_372_){
_start:
{
double v_res_373_; lean_object* v_r_374_; 
v_res_373_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg(v_p_367_, v___x_368_, v_q_369_, v_B_370_, v_i_371_, v_j_372_);
lean_dec(v_p_367_);
v_r_374_ = lean_box_float(v_res_373_);
return v_r_374_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2(lean_object* v_x_375_, double v_a_376_, lean_object* v_p_377_, lean_object* v___x_378_, lean_object* v_i_379_, lean_object* v_j_380_){
_start:
{
lean_object* v___x_381_; double v___x_382_; double v___x_383_; double v___x_384_; double v___x_385_; 
lean_inc_ref(v_x_375_);
lean_inc(v_j_380_);
lean_inc(v_i_379_);
v___x_381_ = lean_apply_2(v_x_375_, v_i_379_, v_j_380_);
v___x_382_ = lean_unbox_float(v___x_381_);
lean_dec_ref(v___x_381_);
v___x_383_ = lean_float_mul(v_a_376_, v___x_382_);
lean_inc(v_p_377_);
v___x_384_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg(v_p_377_, v___x_378_, v_p_377_, v_x_375_, v_i_379_, v_j_380_);
lean_dec(v_p_377_);
v___x_385_ = lean_float_add(v___x_383_, v___x_384_);
return v___x_385_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2___boxed(lean_object* v_x_386_, lean_object* v_a_387_, lean_object* v_p_388_, lean_object* v___x_389_, lean_object* v_i_390_, lean_object* v_j_391_){
_start:
{
double v_a_boxed_392_; double v_res_393_; lean_object* v_r_394_; 
v_a_boxed_392_ = lean_unbox_float(v_a_387_);
lean_dec_ref(v_a_387_);
v_res_393_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2(v_x_386_, v_a_boxed_392_, v_p_388_, v___x_389_, v_i_390_, v_j_391_);
v_r_394_ = lean_box_float(v_res_393_);
return v_r_394_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0(lean_object* v___x_395_, lean_object* v_i_396_, double v_c_397_, lean_object* v_B_398_, lean_object* v_j_399_, lean_object* v_k_400_){
_start:
{
double v___x_401_; double v___x_402_; lean_object* v___x_403_; double v___x_404_; double v___x_405_; 
v___x_401_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v___x_395_, v_i_396_, v_k_400_);
v___x_402_ = lean_float_mul(v_c_397_, v___x_401_);
v___x_403_ = lean_apply_2(v_B_398_, v_k_400_, v_j_399_);
v___x_404_ = lean_unbox_float(v___x_403_);
lean_dec_ref(v___x_403_);
v___x_405_ = lean_float_mul(v___x_402_, v___x_404_);
return v___x_405_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0___boxed(lean_object* v___x_406_, lean_object* v_i_407_, lean_object* v_c_408_, lean_object* v_B_409_, lean_object* v_j_410_, lean_object* v_k_411_){
_start:
{
double v_c_boxed_412_; double v_res_413_; lean_object* v_r_414_; 
v_c_boxed_412_ = lean_unbox_float(v_c_408_);
lean_dec_ref(v_c_408_);
v_res_413_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0(v___x_406_, v_i_407_, v_c_boxed_412_, v_B_409_, v_j_410_, v_k_411_);
lean_dec(v_i_407_);
lean_dec_ref(v___x_406_);
v_r_414_ = lean_box_float(v_res_413_);
return v_r_414_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg(lean_object* v_p_415_, lean_object* v___x_416_, double v_c_417_, lean_object* v_q_418_, lean_object* v_B_419_, lean_object* v_i_420_, lean_object* v_j_421_){
_start:
{
lean_object* v___x_422_; lean_object* v___f_423_; double v___x_424_; 
v___x_422_ = lean_box_float(v_c_417_);
v___f_423_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_423_, 0, v___x_416_);
lean_closure_set(v___f_423_, 1, v_i_420_);
lean_closure_set(v___f_423_, 2, v___x_422_);
lean_closure_set(v___f_423_, 3, v_B_419_);
lean_closure_set(v___f_423_, 4, v_j_421_);
v___x_424_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7_spec__9(v_q_418_, v___f_423_);
return v___x_424_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg___boxed(lean_object* v_p_425_, lean_object* v___x_426_, lean_object* v_c_427_, lean_object* v_q_428_, lean_object* v_B_429_, lean_object* v_i_430_, lean_object* v_j_431_){
_start:
{
double v_c_boxed_432_; double v_res_433_; lean_object* v_r_434_; 
v_c_boxed_432_ = lean_unbox_float(v_c_427_);
lean_dec_ref(v_c_427_);
v_res_433_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg(v_p_425_, v___x_426_, v_c_boxed_432_, v_q_428_, v_B_429_, v_i_430_, v_j_431_);
lean_dec(v_p_425_);
v_r_434_ = lean_box_float(v_res_433_);
return v_r_434_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3(lean_object* v___x_435_, double v_b_436_, lean_object* v_p_437_, double v_c_438_, lean_object* v_s_439_, lean_object* v_i_440_, lean_object* v_j_441_){
_start:
{
double v___x_442_; double v___x_443_; double v___x_444_; double v___x_445_; 
v___x_442_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v___x_435_, v_i_440_, v_j_441_);
v___x_443_ = lean_float_mul(v_b_436_, v___x_442_);
lean_inc(v_p_437_);
v___x_444_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg(v_p_437_, v___x_435_, v_c_438_, v_p_437_, v_s_439_, v_i_440_, v_j_441_);
lean_dec(v_p_437_);
v___x_445_ = lean_float_add(v___x_443_, v___x_444_);
return v___x_445_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3___boxed(lean_object* v___x_446_, lean_object* v_b_447_, lean_object* v_p_448_, lean_object* v_c_449_, lean_object* v_s_450_, lean_object* v_i_451_, lean_object* v_j_452_){
_start:
{
double v_b_boxed_453_; double v_c_boxed_454_; double v_res_455_; lean_object* v_r_456_; 
v_b_boxed_453_ = lean_unbox_float(v_b_447_);
lean_dec_ref(v_b_447_);
v_c_boxed_454_ = lean_unbox_float(v_c_449_);
lean_dec_ref(v_c_449_);
v_res_455_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3(v___x_446_, v_b_boxed_453_, v_p_448_, v_c_boxed_454_, v_s_450_, v_i_451_, v_j_452_);
v_r_456_ = lean_box_float(v_res_455_);
return v_r_456_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11(lean_object* v_p_457_, lean_object* v_q_458_, double v_a_459_, double v_b_460_, double v_c_461_, lean_object* v_x_462_){
_start:
{
lean_object* v___f_463_; lean_object* v___f_464_; lean_object* v___x_465_; lean_object* v_s_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___f_469_; lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___f_472_; lean_object* v___x_473_; 
lean_inc_ref_n(v_x_462_, 2);
v___f_463_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__0___boxed), 3, 1);
lean_closure_set(v___f_463_, 0, v_x_462_);
lean_inc(v_q_458_);
v___f_464_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__1___boxed), 5, 3);
lean_closure_set(v___f_464_, 0, v_q_458_);
lean_closure_set(v___f_464_, 1, v_x_462_);
lean_closure_set(v___f_464_, 2, v___f_463_);
lean_inc_n(v_p_457_, 6);
v___x_465_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_457_, v_p_457_, v___f_464_);
lean_inc_ref(v___x_465_);
v_s_466_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v_s_466_, 0, v___x_465_);
v___x_467_ = lean_box_float(v_b_460_);
v___x_468_ = lean_box_float(v_c_461_);
v___f_469_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__3___boxed), 7, 5);
lean_closure_set(v___f_469_, 0, v___x_465_);
lean_closure_set(v___f_469_, 1, v___x_467_);
lean_closure_set(v___f_469_, 2, v_p_457_);
lean_closure_set(v___f_469_, 3, v___x_468_);
lean_closure_set(v___f_469_, 4, v_s_466_);
v___x_470_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_457_, v_p_457_, v___f_469_);
v___x_471_ = lean_box_float(v_a_459_);
v___f_472_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___lam__2___boxed), 6, 4);
lean_closure_set(v___f_472_, 0, v_x_462_);
lean_closure_set(v___f_472_, 1, v___x_471_);
lean_closure_set(v___f_472_, 2, v_p_457_);
lean_closure_set(v___f_472_, 3, v___x_470_);
v___x_473_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_p_457_, v_q_458_, v___f_472_);
return v___x_473_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11___boxed(lean_object* v_p_474_, lean_object* v_q_475_, lean_object* v_a_476_, lean_object* v_b_477_, lean_object* v_c_478_, lean_object* v_x_479_){
_start:
{
double v_a_boxed_480_; double v_b_boxed_481_; double v_c_boxed_482_; lean_object* v_res_483_; 
v_a_boxed_480_ = lean_unbox_float(v_a_476_);
lean_dec_ref(v_a_476_);
v_b_boxed_481_ = lean_unbox_float(v_b_477_);
lean_dec_ref(v_b_477_);
v_c_boxed_482_ = lean_unbox_float(v_c_478_);
lean_dec_ref(v_c_478_);
v_res_483_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11(v_p_474_, v_q_475_, v_a_boxed_480_, v_b_boxed_481_, v_c_boxed_482_, v_x_479_);
return v_res_483_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8(lean_object* v_p_484_, lean_object* v_q_485_, double v_a_486_, double v_b_487_, double v_c_488_, lean_object* v_x_489_, lean_object* v_x_490_){
_start:
{
lean_object* v_zero_491_; uint8_t v_isZero_492_; 
v_zero_491_ = lean_unsigned_to_nat(0u);
v_isZero_492_ = lean_nat_dec_eq(v_x_489_, v_zero_491_);
if (v_isZero_492_ == 1)
{
lean_dec(v_x_489_);
lean_dec(v_q_485_);
lean_dec(v_p_484_);
return v_x_490_;
}
else
{
lean_object* v___f_493_; lean_object* v_one_494_; lean_object* v_n_495_; lean_object* v___x_496_; 
v___f_493_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___lam__0___boxed), 3, 1);
lean_closure_set(v___f_493_, 0, v_x_490_);
v_one_494_ = lean_unsigned_to_nat(1u);
v_n_495_ = lean_nat_sub(v_x_489_, v_one_494_);
lean_dec(v_x_489_);
lean_inc(v_q_485_);
lean_inc(v_p_484_);
v___x_496_ = lp_TensorEngine_TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11(v_p_484_, v_q_485_, v_a_486_, v_b_487_, v_c_488_, v___f_493_);
v_x_489_ = v_n_495_;
v_x_490_ = v___x_496_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8___boxed(lean_object* v_p_498_, lean_object* v_q_499_, lean_object* v_a_500_, lean_object* v_b_501_, lean_object* v_c_502_, lean_object* v_x_503_, lean_object* v_x_504_){
_start:
{
double v_a_boxed_505_; double v_b_boxed_506_; double v_c_boxed_507_; lean_object* v_res_508_; 
v_a_boxed_505_ = lean_unbox_float(v_a_500_);
lean_dec_ref(v_a_500_);
v_b_boxed_506_ = lean_unbox_float(v_b_501_);
lean_dec_ref(v_b_501_);
v_c_boxed_507_ = lean_unbox_float(v_c_502_);
lean_dec_ref(v_c_502_);
v_res_508_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8(v_p_498_, v_q_499_, v_a_boxed_505_, v_b_boxed_506_, v_c_boxed_507_, v_x_503_, v_x_504_);
return v_res_508_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2(lean_object* v___x_509_, lean_object* v___y_510_, lean_object* v___y_511_){
_start:
{
double v___x_512_; 
v___x_512_ = lp_TensorEngine_TensorEngine_Ops_Stored_get___at___00run_spec__6___redArg(v___x_509_, v___y_511_, v___y_510_);
return v___x_512_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2___boxed(lean_object* v___x_513_, lean_object* v___y_514_, lean_object* v___y_515_){
_start:
{
double v_res_516_; lean_object* v_r_517_; 
v_res_516_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2(v___x_513_, v___y_514_, v___y_515_);
lean_dec(v___y_515_);
lean_dec(v___y_514_);
lean_dec_ref(v___x_513_);
v_r_517_ = lean_box_float(v_res_516_);
return v_r_517_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5(lean_object* v_m_518_, lean_object* v_n_519_, lean_object* v_steps_520_, double v_eps_521_, lean_object* v_g_522_){
_start:
{
double v___x_523_; double v_d_524_; lean_object* v___x_525_; lean_object* v___f_526_; uint8_t v___x_527_; lean_object* v___x_528_; 
lean_inc_ref(v_g_522_);
lean_inc_n(v_n_519_, 2);
lean_inc_n(v_m_518_, 2);
v___x_523_ = lp_TensorEngine_TensorEngine_Ops_nsFrob___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__7(v_m_518_, v_n_519_, v_g_522_);
v_d_524_ = lean_float_add(v___x_523_, v_eps_521_);
v___x_525_ = lean_box_float(v_d_524_);
v___f_526_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__0___boxed), 4, 2);
lean_closure_set(v___f_526_, 0, v_g_522_);
lean_closure_set(v___f_526_, 1, v___x_525_);
v___x_527_ = lean_nat_dec_lt(v_n_519_, v_m_518_);
v___x_528_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_518_, v_n_519_, v___f_526_);
if (v___x_527_ == 0)
{
lean_object* v_x_529_; double v___x_530_; double v___x_531_; double v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; 
v_x_529_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v_x_529_, 0, v___x_528_);
v___x_530_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2;
v___x_531_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3;
v___x_532_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4;
lean_inc(v_n_519_);
lean_inc(v_m_518_);
v___x_533_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_518_, v_n_519_, v_x_529_);
v___x_534_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8(v_m_518_, v_n_519_, v___x_530_, v___x_531_, v___x_532_, v_steps_520_, v___x_533_);
return v___x_534_;
}
else
{
lean_object* v___f_535_; double v___x_536_; double v___x_537_; double v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___f_541_; lean_object* v___x_542_; 
v___f_535_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2___boxed), 3, 1);
lean_closure_set(v___f_535_, 0, v___x_528_);
v___x_536_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2;
v___x_537_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3;
v___x_538_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4;
lean_inc_n(v_m_518_, 2);
lean_inc_n(v_n_519_, 2);
v___x_539_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_n_519_, v_m_518_, v___f_535_);
v___x_540_ = lp_TensorEngine_TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8(v_n_519_, v_m_518_, v___x_536_, v___x_537_, v___x_538_, v_steps_520_, v___x_539_);
v___f_541_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___lam__2___boxed), 3, 1);
lean_closure_set(v___f_541_, 0, v___x_540_);
v___x_542_ = lp_TensorEngine_TensorEngine_Ops_Stored_ofFn___redArg(v_m_518_, v_n_519_, v___f_541_);
return v___x_542_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5___boxed(lean_object* v_m_543_, lean_object* v_n_544_, lean_object* v_steps_545_, lean_object* v_eps_546_, lean_object* v_g_547_){
_start:
{
double v_eps_boxed_548_; lean_object* v_res_549_; 
v_eps_boxed_548_ = lean_unbox_float(v_eps_546_);
lean_dec_ref(v_eps_546_);
v_res_549_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5(v_m_543_, v_n_544_, v_steps_545_, v_eps_boxed_548_, v_g_547_);
return v_res_549_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__5___boxed__const__1(void){
_start:
{
double v___x_555_; lean_object* v___x_556_; 
v___x_555_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4;
v___x_556_ = lean_box_float(v___x_555_);
return v___x_556_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__5(void){
_start:
{
lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; 
v___x_557_ = lean_box(0);
v___x_558_ = lp_TensorEngine_run___closed__5___boxed__const__1;
v___x_559_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_559_, 0, v___x_558_);
lean_ctor_set(v___x_559_, 1, v___x_557_);
return v___x_559_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__6___boxed__const__1(void){
_start:
{
double v___x_560_; lean_object* v___x_561_; 
v___x_560_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3;
v___x_561_ = lean_box_float(v___x_560_);
return v___x_561_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__6(void){
_start:
{
lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; 
v___x_562_ = lean_obj_once(&lp_TensorEngine_run___closed__5, &lp_TensorEngine_run___closed__5_once, _init_lp_TensorEngine_run___closed__5);
v___x_563_ = lp_TensorEngine_run___closed__6___boxed__const__1;
v___x_564_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_564_, 0, v___x_563_);
lean_ctor_set(v___x_564_, 1, v___x_562_);
return v___x_564_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__7___boxed__const__1(void){
_start:
{
double v___x_565_; lean_object* v___x_566_; 
v___x_565_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2;
v___x_566_ = lean_box_float(v___x_565_);
return v___x_566_;
}
}
static lean_object* _init_lp_TensorEngine_run___closed__7(void){
_start:
{
lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; 
v___x_567_ = lean_obj_once(&lp_TensorEngine_run___closed__6, &lp_TensorEngine_run___closed__6_once, _init_lp_TensorEngine_run___closed__6);
v___x_568_ = lp_TensorEngine_run___closed__7___boxed__const__1;
v___x_569_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_569_, 0, v___x_568_);
lean_ctor_set(v___x_569_, 1, v___x_567_);
return v___x_569_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_570_, lean_object* v_a_571_){
_start:
{
lean_object* v___x_572_; uint8_t v___x_573_; 
v___x_572_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_573_ = lean_string_dec_eq(v_x_570_, v___x_572_);
if (v___x_573_ == 0)
{
lean_object* v___x_574_; uint8_t v___x_575_; 
v___x_574_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_575_ = lean_string_dec_eq(v_x_570_, v___x_574_);
if (v___x_575_ == 0)
{
lean_object* v___x_576_; uint8_t v___x_577_; 
v___x_576_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_577_ = lean_string_dec_eq(v_x_570_, v___x_576_);
if (v___x_577_ == 0)
{
lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; 
lean_dec(v_a_571_);
v___x_578_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_579_ = lean_string_append(v___x_578_, v_x_570_);
v___x_580_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___x_581_ = lean_string_append(v___x_579_, v___x_580_);
v___x_582_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_582_, 0, v___x_581_);
return v___x_582_;
}
else
{
lean_object* v___x_583_; 
v___x_583_ = lp_TensorEngine_PrimCheck_nat(v_a_571_);
if (lean_obj_tag(v___x_583_) == 0)
{
lean_object* v_a_584_; lean_object* v___x_586_; uint8_t v_isShared_587_; uint8_t v_isSharedCheck_591_; 
v_a_584_ = lean_ctor_get(v___x_583_, 0);
v_isSharedCheck_591_ = !lean_is_exclusive(v___x_583_);
if (v_isSharedCheck_591_ == 0)
{
v___x_586_ = v___x_583_;
v_isShared_587_ = v_isSharedCheck_591_;
goto v_resetjp_585_;
}
else
{
lean_inc(v_a_584_);
lean_dec(v___x_583_);
v___x_586_ = lean_box(0);
v_isShared_587_ = v_isSharedCheck_591_;
goto v_resetjp_585_;
}
v_resetjp_585_:
{
lean_object* v___x_589_; 
if (v_isShared_587_ == 0)
{
v___x_589_ = v___x_586_;
goto v_reusejp_588_;
}
else
{
lean_object* v_reuseFailAlloc_590_; 
v_reuseFailAlloc_590_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_590_, 0, v_a_584_);
v___x_589_ = v_reuseFailAlloc_590_;
goto v_reusejp_588_;
}
v_reusejp_588_:
{
return v___x_589_;
}
}
}
else
{
lean_object* v_a_592_; lean_object* v_fst_593_; lean_object* v_snd_594_; lean_object* v___x_595_; 
v_a_592_ = lean_ctor_get(v___x_583_, 0);
lean_inc(v_a_592_);
lean_dec_ref_known(v___x_583_, 1);
v_fst_593_ = lean_ctor_get(v_a_592_, 0);
lean_inc(v_fst_593_);
v_snd_594_ = lean_ctor_get(v_a_592_, 1);
lean_inc(v_snd_594_);
lean_dec(v_a_592_);
v___x_595_ = lp_TensorEngine_PrimCheck_float(v_snd_594_);
if (lean_obj_tag(v___x_595_) == 0)
{
lean_object* v_a_596_; lean_object* v___x_598_; uint8_t v_isShared_599_; uint8_t v_isSharedCheck_603_; 
lean_dec(v_fst_593_);
v_a_596_ = lean_ctor_get(v___x_595_, 0);
v_isSharedCheck_603_ = !lean_is_exclusive(v___x_595_);
if (v_isSharedCheck_603_ == 0)
{
v___x_598_ = v___x_595_;
v_isShared_599_ = v_isSharedCheck_603_;
goto v_resetjp_597_;
}
else
{
lean_inc(v_a_596_);
lean_dec(v___x_595_);
v___x_598_ = lean_box(0);
v_isShared_599_ = v_isSharedCheck_603_;
goto v_resetjp_597_;
}
v_resetjp_597_:
{
lean_object* v___x_601_; 
if (v_isShared_599_ == 0)
{
v___x_601_ = v___x_598_;
goto v_reusejp_600_;
}
else
{
lean_object* v_reuseFailAlloc_602_; 
v_reuseFailAlloc_602_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_602_, 0, v_a_596_);
v___x_601_ = v_reuseFailAlloc_602_;
goto v_reusejp_600_;
}
v_reusejp_600_:
{
return v___x_601_;
}
}
}
else
{
lean_object* v_a_604_; lean_object* v_fst_605_; lean_object* v_snd_606_; lean_object* v___x_607_; 
v_a_604_ = lean_ctor_get(v___x_595_, 0);
lean_inc(v_a_604_);
lean_dec_ref_known(v___x_595_, 1);
v_fst_605_ = lean_ctor_get(v_a_604_, 0);
lean_inc(v_fst_605_);
v_snd_606_ = lean_ctor_get(v_a_604_, 1);
lean_inc(v_snd_606_);
lean_dec(v_a_604_);
v___x_607_ = lp_TensorEngine_PrimCheck_float(v_snd_606_);
if (lean_obj_tag(v___x_607_) == 0)
{
lean_object* v_a_608_; lean_object* v___x_610_; uint8_t v_isShared_611_; uint8_t v_isSharedCheck_615_; 
lean_dec(v_fst_605_);
lean_dec(v_fst_593_);
v_a_608_ = lean_ctor_get(v___x_607_, 0);
v_isSharedCheck_615_ = !lean_is_exclusive(v___x_607_);
if (v_isSharedCheck_615_ == 0)
{
v___x_610_ = v___x_607_;
v_isShared_611_ = v_isSharedCheck_615_;
goto v_resetjp_609_;
}
else
{
lean_inc(v_a_608_);
lean_dec(v___x_607_);
v___x_610_ = lean_box(0);
v_isShared_611_ = v_isSharedCheck_615_;
goto v_resetjp_609_;
}
v_resetjp_609_:
{
lean_object* v___x_613_; 
if (v_isShared_611_ == 0)
{
v___x_613_ = v___x_610_;
goto v_reusejp_612_;
}
else
{
lean_object* v_reuseFailAlloc_614_; 
v_reuseFailAlloc_614_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_614_, 0, v_a_608_);
v___x_613_ = v_reuseFailAlloc_614_;
goto v_reusejp_612_;
}
v_reusejp_612_:
{
return v___x_613_;
}
}
}
else
{
lean_object* v_a_616_; lean_object* v_fst_617_; lean_object* v_snd_618_; lean_object* v___x_619_; 
v_a_616_ = lean_ctor_get(v___x_607_, 0);
lean_inc(v_a_616_);
lean_dec_ref_known(v___x_607_, 1);
v_fst_617_ = lean_ctor_get(v_a_616_, 0);
lean_inc(v_fst_617_);
v_snd_618_ = lean_ctor_get(v_a_616_, 1);
lean_inc(v_snd_618_);
lean_dec(v_a_616_);
v___x_619_ = lp_TensorEngine_PrimCheck_float(v_snd_618_);
if (lean_obj_tag(v___x_619_) == 0)
{
lean_object* v_a_620_; lean_object* v___x_622_; uint8_t v_isShared_623_; uint8_t v_isSharedCheck_627_; 
lean_dec(v_fst_617_);
lean_dec(v_fst_605_);
lean_dec(v_fst_593_);
v_a_620_ = lean_ctor_get(v___x_619_, 0);
v_isSharedCheck_627_ = !lean_is_exclusive(v___x_619_);
if (v_isSharedCheck_627_ == 0)
{
v___x_622_ = v___x_619_;
v_isShared_623_ = v_isSharedCheck_627_;
goto v_resetjp_621_;
}
else
{
lean_inc(v_a_620_);
lean_dec(v___x_619_);
v___x_622_ = lean_box(0);
v_isShared_623_ = v_isSharedCheck_627_;
goto v_resetjp_621_;
}
v_resetjp_621_:
{
lean_object* v___x_625_; 
if (v_isShared_623_ == 0)
{
v___x_625_ = v___x_622_;
goto v_reusejp_624_;
}
else
{
lean_object* v_reuseFailAlloc_626_; 
v_reuseFailAlloc_626_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_626_, 0, v_a_620_);
v___x_625_ = v_reuseFailAlloc_626_;
goto v_reusejp_624_;
}
v_reusejp_624_:
{
return v___x_625_;
}
}
}
else
{
lean_object* v_a_628_; lean_object* v_fst_629_; lean_object* v_snd_630_; lean_object* v___x_631_; 
v_a_628_ = lean_ctor_get(v___x_619_, 0);
lean_inc(v_a_628_);
lean_dec_ref_known(v___x_619_, 1);
v_fst_629_ = lean_ctor_get(v_a_628_, 0);
lean_inc(v_fst_629_);
v_snd_630_ = lean_ctor_get(v_a_628_, 1);
lean_inc(v_snd_630_);
lean_dec(v_a_628_);
lean_inc(v_fst_593_);
v___x_631_ = lp_TensorEngine_PrimCheck_vector(v_fst_593_, v_snd_630_);
if (lean_obj_tag(v___x_631_) == 0)
{
lean_object* v_a_632_; lean_object* v___x_634_; uint8_t v_isShared_635_; uint8_t v_isSharedCheck_639_; 
lean_dec(v_fst_629_);
lean_dec(v_fst_617_);
lean_dec(v_fst_605_);
lean_dec(v_fst_593_);
v_a_632_ = lean_ctor_get(v___x_631_, 0);
v_isSharedCheck_639_ = !lean_is_exclusive(v___x_631_);
if (v_isSharedCheck_639_ == 0)
{
v___x_634_ = v___x_631_;
v_isShared_635_ = v_isSharedCheck_639_;
goto v_resetjp_633_;
}
else
{
lean_inc(v_a_632_);
lean_dec(v___x_631_);
v___x_634_ = lean_box(0);
v_isShared_635_ = v_isSharedCheck_639_;
goto v_resetjp_633_;
}
v_resetjp_633_:
{
lean_object* v___x_637_; 
if (v_isShared_635_ == 0)
{
v___x_637_ = v___x_634_;
goto v_reusejp_636_;
}
else
{
lean_object* v_reuseFailAlloc_638_; 
v_reuseFailAlloc_638_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_638_, 0, v_a_632_);
v___x_637_ = v_reuseFailAlloc_638_;
goto v_reusejp_636_;
}
v_reusejp_636_:
{
return v___x_637_;
}
}
}
else
{
lean_object* v_a_640_; lean_object* v___x_642_; uint8_t v_isShared_643_; uint8_t v_isSharedCheck_662_; 
v_a_640_ = lean_ctor_get(v___x_631_, 0);
v_isSharedCheck_662_ = !lean_is_exclusive(v___x_631_);
if (v_isSharedCheck_662_ == 0)
{
v___x_642_ = v___x_631_;
v_isShared_643_ = v_isSharedCheck_662_;
goto v_resetjp_641_;
}
else
{
lean_inc(v_a_640_);
lean_dec(v___x_631_);
v___x_642_ = lean_box(0);
v_isShared_643_ = v_isSharedCheck_662_;
goto v_resetjp_641_;
}
v_resetjp_641_:
{
lean_object* v_fst_644_; lean_object* v_snd_645_; lean_object* v___x_647_; uint8_t v_isShared_648_; uint8_t v_isSharedCheck_661_; 
v_fst_644_ = lean_ctor_get(v_a_640_, 0);
v_snd_645_ = lean_ctor_get(v_a_640_, 1);
v_isSharedCheck_661_ = !lean_is_exclusive(v_a_640_);
if (v_isSharedCheck_661_ == 0)
{
v___x_647_ = v_a_640_;
v_isShared_648_ = v_isSharedCheck_661_;
goto v_resetjp_646_;
}
else
{
lean_inc(v_snd_645_);
lean_inc(v_fst_644_);
lean_dec(v_a_640_);
v___x_647_ = lean_box(0);
v_isShared_648_ = v_isSharedCheck_661_;
goto v_resetjp_646_;
}
v_resetjp_646_:
{
lean_object* v___x_649_; lean_object* v___x_650_; double v___x_651_; double v___x_652_; double v___x_653_; lean_object* v___x_654_; lean_object* v___x_656_; 
lean_inc(v_fst_593_);
v___x_649_ = l_List_range(v_fst_593_);
v___x_650_ = lean_box(0);
v___x_651_ = lean_unbox_float(v_fst_605_);
lean_dec(v_fst_605_);
v___x_652_ = lean_unbox_float(v_fst_617_);
lean_dec(v_fst_617_);
v___x_653_ = lean_unbox_float(v_fst_629_);
lean_dec(v_fst_629_);
v___x_654_ = lp_TensorEngine_List_mapTR_loop___at___00run_spec__1(v___x_651_, v___x_652_, v___x_653_, v_fst_593_, v_fst_644_, v___x_649_, v___x_650_);
if (v_isShared_648_ == 0)
{
lean_ctor_set(v___x_647_, 0, v___x_654_);
v___x_656_ = v___x_647_;
goto v_reusejp_655_;
}
else
{
lean_object* v_reuseFailAlloc_660_; 
v_reuseFailAlloc_660_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_660_, 0, v___x_654_);
lean_ctor_set(v_reuseFailAlloc_660_, 1, v_snd_645_);
v___x_656_ = v_reuseFailAlloc_660_;
goto v_reusejp_655_;
}
v_reusejp_655_:
{
lean_object* v___x_658_; 
if (v_isShared_643_ == 0)
{
lean_ctor_set(v___x_642_, 0, v___x_656_);
v___x_658_ = v___x_642_;
goto v_reusejp_657_;
}
else
{
lean_object* v_reuseFailAlloc_659_; 
v_reuseFailAlloc_659_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_659_, 0, v___x_656_);
v___x_658_ = v_reuseFailAlloc_659_;
goto v_reusejp_657_;
}
v_reusejp_657_:
{
return v___x_658_;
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
else
{
lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; 
v___x_663_ = lean_obj_once(&lp_TensorEngine_run___closed__7, &lp_TensorEngine_run___closed__7_once, _init_lp_TensorEngine_run___closed__7);
v___x_664_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_664_, 0, v___x_663_);
lean_ctor_set(v___x_664_, 1, v_a_571_);
v___x_665_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_665_, 0, v___x_664_);
return v___x_665_;
}
}
else
{
lean_object* v___x_666_; 
v___x_666_ = lp_TensorEngine_PrimCheck_nat(v_a_571_);
if (lean_obj_tag(v___x_666_) == 0)
{
lean_object* v_a_667_; lean_object* v___x_669_; uint8_t v_isShared_670_; uint8_t v_isSharedCheck_674_; 
v_a_667_ = lean_ctor_get(v___x_666_, 0);
v_isSharedCheck_674_ = !lean_is_exclusive(v___x_666_);
if (v_isSharedCheck_674_ == 0)
{
v___x_669_ = v___x_666_;
v_isShared_670_ = v_isSharedCheck_674_;
goto v_resetjp_668_;
}
else
{
lean_inc(v_a_667_);
lean_dec(v___x_666_);
v___x_669_ = lean_box(0);
v_isShared_670_ = v_isSharedCheck_674_;
goto v_resetjp_668_;
}
v_resetjp_668_:
{
lean_object* v___x_672_; 
if (v_isShared_670_ == 0)
{
v___x_672_ = v___x_669_;
goto v_reusejp_671_;
}
else
{
lean_object* v_reuseFailAlloc_673_; 
v_reuseFailAlloc_673_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_673_, 0, v_a_667_);
v___x_672_ = v_reuseFailAlloc_673_;
goto v_reusejp_671_;
}
v_reusejp_671_:
{
return v___x_672_;
}
}
}
else
{
lean_object* v_a_675_; lean_object* v_fst_676_; lean_object* v_snd_677_; lean_object* v___x_678_; 
v_a_675_ = lean_ctor_get(v___x_666_, 0);
lean_inc(v_a_675_);
lean_dec_ref_known(v___x_666_, 1);
v_fst_676_ = lean_ctor_get(v_a_675_, 0);
lean_inc(v_fst_676_);
v_snd_677_ = lean_ctor_get(v_a_675_, 1);
lean_inc(v_snd_677_);
lean_dec(v_a_675_);
v___x_678_ = lp_TensorEngine_PrimCheck_nat(v_snd_677_);
if (lean_obj_tag(v___x_678_) == 0)
{
lean_object* v_a_679_; lean_object* v___x_681_; uint8_t v_isShared_682_; uint8_t v_isSharedCheck_686_; 
lean_dec(v_fst_676_);
v_a_679_ = lean_ctor_get(v___x_678_, 0);
v_isSharedCheck_686_ = !lean_is_exclusive(v___x_678_);
if (v_isSharedCheck_686_ == 0)
{
v___x_681_ = v___x_678_;
v_isShared_682_ = v_isSharedCheck_686_;
goto v_resetjp_680_;
}
else
{
lean_inc(v_a_679_);
lean_dec(v___x_678_);
v___x_681_ = lean_box(0);
v_isShared_682_ = v_isSharedCheck_686_;
goto v_resetjp_680_;
}
v_resetjp_680_:
{
lean_object* v___x_684_; 
if (v_isShared_682_ == 0)
{
v___x_684_ = v___x_681_;
goto v_reusejp_683_;
}
else
{
lean_object* v_reuseFailAlloc_685_; 
v_reuseFailAlloc_685_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_685_, 0, v_a_679_);
v___x_684_ = v_reuseFailAlloc_685_;
goto v_reusejp_683_;
}
v_reusejp_683_:
{
return v___x_684_;
}
}
}
else
{
lean_object* v_a_687_; lean_object* v_fst_688_; lean_object* v_snd_689_; lean_object* v___x_690_; 
v_a_687_ = lean_ctor_get(v___x_678_, 0);
lean_inc(v_a_687_);
lean_dec_ref_known(v___x_678_, 1);
v_fst_688_ = lean_ctor_get(v_a_687_, 0);
lean_inc(v_fst_688_);
v_snd_689_ = lean_ctor_get(v_a_687_, 1);
lean_inc(v_snd_689_);
lean_dec(v_a_687_);
v___x_690_ = lp_TensorEngine_PrimCheck_nat(v_snd_689_);
if (lean_obj_tag(v___x_690_) == 0)
{
lean_object* v_a_691_; lean_object* v___x_693_; uint8_t v_isShared_694_; uint8_t v_isSharedCheck_698_; 
lean_dec(v_fst_688_);
lean_dec(v_fst_676_);
v_a_691_ = lean_ctor_get(v___x_690_, 0);
v_isSharedCheck_698_ = !lean_is_exclusive(v___x_690_);
if (v_isSharedCheck_698_ == 0)
{
v___x_693_ = v___x_690_;
v_isShared_694_ = v_isSharedCheck_698_;
goto v_resetjp_692_;
}
else
{
lean_inc(v_a_691_);
lean_dec(v___x_690_);
v___x_693_ = lean_box(0);
v_isShared_694_ = v_isSharedCheck_698_;
goto v_resetjp_692_;
}
v_resetjp_692_:
{
lean_object* v___x_696_; 
if (v_isShared_694_ == 0)
{
v___x_696_ = v___x_693_;
goto v_reusejp_695_;
}
else
{
lean_object* v_reuseFailAlloc_697_; 
v_reuseFailAlloc_697_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_697_, 0, v_a_691_);
v___x_696_ = v_reuseFailAlloc_697_;
goto v_reusejp_695_;
}
v_reusejp_695_:
{
return v___x_696_;
}
}
}
else
{
lean_object* v_a_699_; lean_object* v_fst_700_; lean_object* v_snd_701_; lean_object* v___x_702_; 
v_a_699_ = lean_ctor_get(v___x_690_, 0);
lean_inc(v_a_699_);
lean_dec_ref_known(v___x_690_, 1);
v_fst_700_ = lean_ctor_get(v_a_699_, 0);
lean_inc(v_fst_700_);
v_snd_701_ = lean_ctor_get(v_a_699_, 1);
lean_inc(v_snd_701_);
lean_dec(v_a_699_);
v___x_702_ = lp_TensorEngine_PrimCheck_float(v_snd_701_);
if (lean_obj_tag(v___x_702_) == 0)
{
lean_object* v_a_703_; lean_object* v___x_705_; uint8_t v_isShared_706_; uint8_t v_isSharedCheck_710_; 
lean_dec(v_fst_700_);
lean_dec(v_fst_688_);
lean_dec(v_fst_676_);
v_a_703_ = lean_ctor_get(v___x_702_, 0);
v_isSharedCheck_710_ = !lean_is_exclusive(v___x_702_);
if (v_isSharedCheck_710_ == 0)
{
v___x_705_ = v___x_702_;
v_isShared_706_ = v_isSharedCheck_710_;
goto v_resetjp_704_;
}
else
{
lean_inc(v_a_703_);
lean_dec(v___x_702_);
v___x_705_ = lean_box(0);
v_isShared_706_ = v_isSharedCheck_710_;
goto v_resetjp_704_;
}
v_resetjp_704_:
{
lean_object* v___x_708_; 
if (v_isShared_706_ == 0)
{
v___x_708_ = v___x_705_;
goto v_reusejp_707_;
}
else
{
lean_object* v_reuseFailAlloc_709_; 
v_reuseFailAlloc_709_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_709_, 0, v_a_703_);
v___x_708_ = v_reuseFailAlloc_709_;
goto v_reusejp_707_;
}
v_reusejp_707_:
{
return v___x_708_;
}
}
}
else
{
lean_object* v_a_711_; lean_object* v_fst_712_; lean_object* v_snd_713_; lean_object* v___x_714_; 
v_a_711_ = lean_ctor_get(v___x_702_, 0);
lean_inc(v_a_711_);
lean_dec_ref_known(v___x_702_, 1);
v_fst_712_ = lean_ctor_get(v_a_711_, 0);
lean_inc(v_fst_712_);
v_snd_713_ = lean_ctor_get(v_a_711_, 1);
lean_inc(v_snd_713_);
lean_dec(v_a_711_);
lean_inc(v_fst_688_);
v___x_714_ = lp_TensorEngine_PrimCheck_matrix(v_fst_676_, v_fst_688_, v_snd_713_);
if (lean_obj_tag(v___x_714_) == 0)
{
lean_object* v_a_715_; lean_object* v___x_717_; uint8_t v_isShared_718_; uint8_t v_isSharedCheck_722_; 
lean_dec(v_fst_712_);
lean_dec(v_fst_700_);
lean_dec(v_fst_688_);
lean_dec(v_fst_676_);
v_a_715_ = lean_ctor_get(v___x_714_, 0);
v_isSharedCheck_722_ = !lean_is_exclusive(v___x_714_);
if (v_isSharedCheck_722_ == 0)
{
v___x_717_ = v___x_714_;
v_isShared_718_ = v_isSharedCheck_722_;
goto v_resetjp_716_;
}
else
{
lean_inc(v_a_715_);
lean_dec(v___x_714_);
v___x_717_ = lean_box(0);
v_isShared_718_ = v_isSharedCheck_722_;
goto v_resetjp_716_;
}
v_resetjp_716_:
{
lean_object* v___x_720_; 
if (v_isShared_718_ == 0)
{
v___x_720_ = v___x_717_;
goto v_reusejp_719_;
}
else
{
lean_object* v_reuseFailAlloc_721_; 
v_reuseFailAlloc_721_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_721_, 0, v_a_715_);
v___x_720_ = v_reuseFailAlloc_721_;
goto v_reusejp_719_;
}
v_reusejp_719_:
{
return v___x_720_;
}
}
}
else
{
lean_object* v_a_723_; lean_object* v___x_725_; uint8_t v_isShared_726_; uint8_t v_isSharedCheck_743_; 
v_a_723_ = lean_ctor_get(v___x_714_, 0);
v_isSharedCheck_743_ = !lean_is_exclusive(v___x_714_);
if (v_isSharedCheck_743_ == 0)
{
v___x_725_ = v___x_714_;
v_isShared_726_ = v_isSharedCheck_743_;
goto v_resetjp_724_;
}
else
{
lean_inc(v_a_723_);
lean_dec(v___x_714_);
v___x_725_ = lean_box(0);
v_isShared_726_ = v_isSharedCheck_743_;
goto v_resetjp_724_;
}
v_resetjp_724_:
{
lean_object* v_fst_727_; lean_object* v_snd_728_; lean_object* v___x_730_; uint8_t v_isShared_731_; uint8_t v_isSharedCheck_742_; 
v_fst_727_ = lean_ctor_get(v_a_723_, 0);
v_snd_728_ = lean_ctor_get(v_a_723_, 1);
v_isSharedCheck_742_ = !lean_is_exclusive(v_a_723_);
if (v_isSharedCheck_742_ == 0)
{
v___x_730_ = v_a_723_;
v_isShared_731_ = v_isSharedCheck_742_;
goto v_resetjp_729_;
}
else
{
lean_inc(v_snd_728_);
lean_inc(v_fst_727_);
lean_dec(v_a_723_);
v___x_730_ = lean_box(0);
v_isShared_731_ = v_isSharedCheck_742_;
goto v_resetjp_729_;
}
v_resetjp_729_:
{
double v___x_732_; lean_object* v___x_733_; lean_object* v___f_734_; lean_object* v___x_735_; lean_object* v___x_737_; 
v___x_732_ = lean_unbox_float(v_fst_712_);
lean_dec(v_fst_712_);
lean_inc(v_fst_688_);
lean_inc(v_fst_676_);
v___x_733_ = lp_TensorEngine_TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5(v_fst_676_, v_fst_688_, v_fst_700_, v___x_732_, v_fst_727_);
v___f_734_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 3, 1);
lean_closure_set(v___f_734_, 0, v___x_733_);
v___x_735_ = lp_TensorEngine_PrimCheck_flatten(v_fst_676_, v_fst_688_, v___f_734_);
if (v_isShared_731_ == 0)
{
lean_ctor_set(v___x_730_, 0, v___x_735_);
v___x_737_ = v___x_730_;
goto v_reusejp_736_;
}
else
{
lean_object* v_reuseFailAlloc_741_; 
v_reuseFailAlloc_741_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_741_, 0, v___x_735_);
lean_ctor_set(v_reuseFailAlloc_741_, 1, v_snd_728_);
v___x_737_ = v_reuseFailAlloc_741_;
goto v_reusejp_736_;
}
v_reusejp_736_:
{
lean_object* v___x_739_; 
if (v_isShared_726_ == 0)
{
lean_ctor_set(v___x_725_, 0, v___x_737_);
v___x_739_ = v___x_725_;
goto v_reusejp_738_;
}
else
{
lean_object* v_reuseFailAlloc_740_; 
v_reuseFailAlloc_740_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_740_, 0, v___x_737_);
v___x_739_ = v_reuseFailAlloc_740_;
goto v_reusejp_738_;
}
v_reusejp_738_:
{
return v___x_739_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_744_, lean_object* v_a_745_){
_start:
{
lean_object* v_res_746_; 
v_res_746_ = lp_TensorEngine_run(v_x_744_, v_a_745_);
lean_dec_ref(v_x_744_);
return v_res_746_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13(lean_object* v_p_747_, lean_object* v_q_748_, lean_object* v_r_749_, lean_object* v_A_750_, lean_object* v_B_751_, lean_object* v_i_752_, lean_object* v_j_753_){
_start:
{
double v___x_754_; 
v___x_754_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___redArg(v_q_748_, v_A_750_, v_B_751_, v_i_752_, v_j_753_);
return v___x_754_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___boxed(lean_object* v_p_755_, lean_object* v_q_756_, lean_object* v_r_757_, lean_object* v_A_758_, lean_object* v_B_759_, lean_object* v_i_760_, lean_object* v_j_761_){
_start:
{
double v_res_762_; lean_object* v_r_763_; 
v_res_762_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13(v_p_755_, v_q_756_, v_r_757_, v_A_758_, v_B_759_, v_i_760_, v_j_761_);
lean_dec(v_r_757_);
lean_dec(v_p_755_);
v_r_763_ = lean_box_float(v_res_762_);
return v_r_763_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15(lean_object* v_p_764_, lean_object* v___x_765_, double v_c_766_, lean_object* v_p_767_, lean_object* v_q_768_, lean_object* v_r_769_, lean_object* v_B_770_, lean_object* v_i_771_, lean_object* v_j_772_){
_start:
{
double v___x_773_; 
v___x_773_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___redArg(v_p_764_, v___x_765_, v_c_766_, v_q_768_, v_B_770_, v_i_771_, v_j_772_);
return v___x_773_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15___boxed(lean_object* v_p_774_, lean_object* v___x_775_, lean_object* v_c_776_, lean_object* v_p_777_, lean_object* v_q_778_, lean_object* v_r_779_, lean_object* v_B_780_, lean_object* v_i_781_, lean_object* v_j_782_){
_start:
{
double v_c_boxed_783_; double v_res_784_; lean_object* v_r_785_; 
v_c_boxed_783_ = lean_unbox_float(v_c_776_);
lean_dec_ref(v_c_776_);
v_res_784_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__15(v_p_774_, v___x_775_, v_c_boxed_783_, v_p_777_, v_q_778_, v_r_779_, v_B_780_, v_i_781_, v_j_782_);
lean_dec(v_r_779_);
lean_dec(v_p_777_);
lean_dec(v_p_774_);
v_r_785_ = lean_box_float(v_res_784_);
return v_r_785_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16(lean_object* v_p_786_, lean_object* v___x_787_, lean_object* v_p_788_, lean_object* v_q_789_, lean_object* v_r_790_, lean_object* v_B_791_, lean_object* v_i_792_, lean_object* v_j_793_){
_start:
{
double v___x_794_; 
v___x_794_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___redArg(v_p_786_, v___x_787_, v_q_789_, v_B_791_, v_i_792_, v_j_793_);
return v___x_794_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16___boxed(lean_object* v_p_795_, lean_object* v___x_796_, lean_object* v_p_797_, lean_object* v_q_798_, lean_object* v_r_799_, lean_object* v_B_800_, lean_object* v_i_801_, lean_object* v_j_802_){
_start:
{
double v_res_803_; lean_object* v_r_804_; 
v_res_803_ = lp_TensorEngine_TensorEngine_Ops_nsMatmul___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__13___at___00TensorEngine_Ops_nsStep___at___00TensorEngine_Ops_nsIter___at___00TensorEngine_Ops_orthogonaliseStored___at___00run_spec__5_spec__8_spec__11_spec__16(v_p_795_, v___x_796_, v_p_797_, v_q_798_, v_r_799_, v_B_800_, v_i_801_, v_j_802_);
lean_dec(v_r_799_);
lean_dec(v_p_797_);
lean_dec(v_p_795_);
v_r_804_ = lean_box_float(v_res_803_);
return v_r_804_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_807_; lean_object* v___x_808_; 
v___x_807_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_808_ = lp_TensorEngine_PrimCheck_mainWith(v___x_807_);
return v___x_808_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_809_){
_start:
{
lean_object* v_res_810_; 
v_res_810_ = _lean_main();
return v_res_810_;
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
lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2 = _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00run_spec__2();
lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3 = _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00run_spec__3();
lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4 = _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00run_spec__4();
lp_TensorEngine_run___closed__5___boxed__const__1 = _init_lp_TensorEngine_run___closed__5___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__5___boxed__const__1);
lp_TensorEngine_run___closed__6___boxed__const__1 = _init_lp_TensorEngine_run___closed__6___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__6___boxed__const__1);
lp_TensorEngine_run___closed__7___boxed__const__1 = _init_lp_TensorEngine_run___closed__7___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_run___closed__7___boxed__const__1);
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
