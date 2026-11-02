// Lean compiler output
// Module: PrimCheck.Elementwise
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Elementwise public import TensorEngine.Ops.NormResidual public import TensorEngine.Ops.Gelu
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
double lean_float_mul(double, double);
double lean_float_of_nat(lean_object*);
lean_object* l_List_finRange(lean_object*);
double lean_float_add(double, double);
double lean_float_negate(double);
double exp(double);
double lean_float_div(double, double);
double sqrt(double);
double lp_TensorEngine_TensorEngine_Ops_floatErf(double);
extern double lp_TensorEngine_TensorEngine_Ops_floatPi;
uint8_t lean_float_decLe(double, double);
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
uint8_t lean_float_decLt(double, double);
double lean_float_sub(double, double);
double tanh(double);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_values(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_get_size(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lean_array_fget_borrowed(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_reindex___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_token(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_tanhAct___at___00activation_spec__5(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct___at___00activation_spec__5___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_activation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_activation___closed__0 = (const lean_object*)&lp_TensorEngine_activation___closed__0_value;
static const lean_string_object lp_TensorEngine_activation___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "tanh"};
static const lean_object* lp_TensorEngine_activation___closed__1 = (const lean_object*)&lp_TensorEngine_activation___closed__1_value;
static const lean_string_object lp_TensorEngine_activation___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sigmoid"};
static const lean_object* lp_TensorEngine_activation___closed__2 = (const lean_object*)&lp_TensorEngine_activation___closed__2_value;
static const lean_string_object lp_TensorEngine_activation___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "silu"};
static const lean_object* lp_TensorEngine_activation___closed__3 = (const lean_object*)&lp_TensorEngine_activation___closed__3_value;
static const lean_string_object lp_TensorEngine_activation___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gelu"};
static const lean_object* lp_TensorEngine_activation___closed__4 = (const lean_object*)&lp_TensorEngine_activation___closed__4_value;
static const lean_string_object lp_TensorEngine_activation___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "relu6"};
static const lean_object* lp_TensorEngine_activation___closed__5 = (const lean_object*)&lp_TensorEngine_activation___closed__5_value;
static const lean_string_object lp_TensorEngine_activation___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hardsigmoid"};
static const lean_object* lp_TensorEngine_activation___closed__6 = (const lean_object*)&lp_TensorEngine_activation___closed__6_value;
static const lean_string_object lp_TensorEngine_activation___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "unknown activation '"};
static const lean_object* lp_TensorEngine_activation___closed__7 = (const lean_object*)&lp_TensorEngine_activation___closed__7_value;
static const lean_string_object lp_TensorEngine_activation___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_activation___closed__8 = (const lean_object*)&lp_TensorEngine_activation___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_activation(lean_object*, double);
LEAN_EXPORT lean_object* lp_TensorEngine_activation___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_activationVjp(lean_object*, double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_activationVjp___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4(double, double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpB___at___00run_spec__5(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB___at___00run_spec__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7(double, double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13(double, double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_offsetBy___at___00run_spec__14(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy___at___00run_spec__14___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_mulElem___at___00run_spec__15(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem___at___00run_spec__15___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_scaleBy___at___00run_spec__16(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy___at___00run_spec__16___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainMul___at___00run_spec__17(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul___at___00run_spec__17___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasAdd___at___00run_spec__18(double, double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd___at___00run_spec__18___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__6(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__8(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__8___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__9(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0(double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__10(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__11(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__12(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__12___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0(double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__13(lean_object*, double, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__13___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__14(lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__14___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__15(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__15___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__17(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__17___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__18(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__18___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__19(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__19___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__20(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__20___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16(lean_object*, double, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12(lean_object*, double, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "act_vjp"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "bias"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gain"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_string_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "scale"};
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
static const lean_string_object lp_TensorEngine_run___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mul"};
static const lean_object* lp_TensorEngine_run___closed__5 = (const lean_object*)&lp_TensorEngine_run___closed__5_value;
static const lean_string_object lp_TensorEngine_run___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "offset"};
static const lean_object* lp_TensorEngine_run___closed__6 = (const lean_object*)&lp_TensorEngine_run___closed__6_value;
static const lean_string_object lp_TensorEngine_run___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_run___closed__7 = (const lean_object*)&lp_TensorEngine_run___closed__7_value;
static const lean_string_object lp_TensorEngine_run___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "residual_stack"};
static const lean_object* lp_TensorEngine_run___closed__8 = (const lean_object*)&lp_TensorEngine_run___closed__8_value;
static const lean_string_object lp_TensorEngine_run___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "normresidual"};
static const lean_object* lp_TensorEngine_run___closed__9 = (const lean_object*)&lp_TensorEngine_run___closed__9_value;
static const lean_string_object lp_TensorEngine_run___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "normresidual_vjp"};
static const lean_object* lp_TensorEngine_run___closed__10 = (const lean_object*)&lp_TensorEngine_run___closed__10_value;
static const lean_string_object lp_TensorEngine_run___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "lerp"};
static const lean_object* lp_TensorEngine_run___closed__11 = (const lean_object*)&lp_TensorEngine_run___closed__11_value;
static const lean_string_object lp_TensorEngine_run___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "lerp_vjp"};
static const lean_object* lp_TensorEngine_run___closed__12 = (const lean_object*)&lp_TensorEngine_run___closed__12_value;
static const lean_string_object lp_TensorEngine_run___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "reindex"};
static const lean_object* lp_TensorEngine_run___closed__13 = (const lean_object*)&lp_TensorEngine_run___closed__13_value;
static const lean_string_object lp_TensorEngine_run___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_run___closed__14 = (const lean_object*)&lp_TensorEngine_run___closed__14_value;
static const lean_string_object lp_TensorEngine_run___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "expand"};
static const lean_object* lp_TensorEngine_run___closed__15 = (const lean_object*)&lp_TensorEngine_run___closed__15_value;
static const lean_string_object lp_TensorEngine_run___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "expand_vjp"};
static const lean_object* lp_TensorEngine_run___closed__16 = (const lean_object*)&lp_TensorEngine_run___closed__16_value;
static const lean_string_object lp_TensorEngine_run___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "bias_vjp"};
static const lean_object* lp_TensorEngine_run___closed__17 = (const lean_object*)&lp_TensorEngine_run___closed__17_value;
static const lean_string_object lp_TensorEngine_run___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "gain_vjp"};
static const lean_object* lp_TensorEngine_run___closed__18 = (const lean_object*)&lp_TensorEngine_run___closed__18_value;
static const lean_string_object lp_TensorEngine_run___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__19 = (const lean_object*)&lp_TensorEngine_run___closed__19_value;
static const lean_array_object lp_TensorEngine_run___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_run___closed__20 = (const lean_object*)&lp_TensorEngine_run___closed__20_value;
static const lean_string_object lp_TensorEngine_run___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "reindex: n = 0"};
static const lean_object* lp_TensorEngine_run___closed__21 = (const lean_object*)&lp_TensorEngine_run___closed__21_value;
static const lean_ctor_object lp_TensorEngine_run___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_run___closed__21_value)}};
static const lean_object* lp_TensorEngine_run___closed__22 = (const lean_object*)&lp_TensorEngine_run___closed__22_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0(void){
_start:
{
lean_object* v___x_1_; double v___x_2_; 
v___x_1_ = lean_unsigned_to_nat(6u);
v___x_2_ = lean_float_of_nat(v___x_1_);
return v___x_2_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1(void){
_start:
{
lean_object* v___x_3_; double v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = lean_float_of_nat(v___x_3_);
return v___x_4_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2(void){
_start:
{
lean_object* v___x_5_; double v___x_6_; 
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = lean_float_of_nat(v___x_5_);
return v___x_6_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3(void){
_start:
{
double v___x_7_; double v___x_8_; double v___x_9_; 
v___x_7_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2);
v___x_8_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_9_ = lean_float_div(v___x_8_, v___x_7_);
return v___x_9_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4(void){
_start:
{
lean_object* v___x_10_; double v___x_11_; 
v___x_10_ = lean_unsigned_to_nat(0u);
v___x_11_ = lean_float_of_nat(v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0(double v_x_12_){
_start:
{
double v___x_13_; double v___x_14_; double v___x_15_; double v___y_17_; double v___x_19_; double v___x_20_; double v___x_21_; uint8_t v___x_22_; 
v___x_13_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0);
v___x_14_ = lean_float_div(v_x_12_, v___x_13_);
v___x_15_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_19_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_20_ = lean_float_add(v___x_14_, v___x_19_);
v___x_21_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_22_ = lean_float_decLe(v___x_20_, v___x_21_);
if (v___x_22_ == 0)
{
v___y_17_ = v___x_20_;
goto v___jp_16_;
}
else
{
v___y_17_ = v___x_21_;
goto v___jp_16_;
}
v___jp_16_:
{
uint8_t v___x_18_; 
v___x_18_ = lean_float_decLe(v___y_17_, v___x_15_);
if (v___x_18_ == 0)
{
return v___x_15_;
}
else
{
return v___y_17_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___boxed(lean_object* v_x_23_){
_start:
{
double v_x_boxed_24_; double v_res_25_; lean_object* v_r_26_; 
v_x_boxed_24_ = lean_unbox_float(v_x_23_);
lean_dec_ref(v_x_23_);
v_res_25_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0(v_x_boxed_24_);
v_r_26_ = lean_box_float(v_res_25_);
return v_r_26_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1(double v_x_27_){
_start:
{
double v___y_29_; double v___x_32_; uint8_t v___x_33_; 
v___x_32_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_33_ = lean_float_decLe(v_x_27_, v___x_32_);
if (v___x_33_ == 0)
{
v___y_29_ = v_x_27_;
goto v___jp_28_;
}
else
{
v___y_29_ = v___x_32_;
goto v___jp_28_;
}
v___jp_28_:
{
double v___x_30_; uint8_t v___x_31_; 
v___x_30_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0);
v___x_31_ = lean_float_decLe(v___y_29_, v___x_30_);
if (v___x_31_ == 0)
{
return v___x_30_;
}
else
{
return v___y_29_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1___boxed(lean_object* v_x_34_){
_start:
{
double v_x_boxed_35_; double v_res_36_; lean_object* v_r_37_; 
v_x_boxed_35_ = lean_unbox_float(v_x_34_);
lean_dec_ref(v_x_34_);
v_res_36_ = lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1(v_x_boxed_35_);
v_r_37_ = lean_box_float(v_res_36_);
return v_r_37_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0(void){
_start:
{
double v___x_38_; double v___x_39_; 
v___x_38_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_39_ = sqrt(v___x_38_);
return v___x_39_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2(double v_x_40_){
_start:
{
double v___x_41_; double v___x_42_; double v___x_43_; double v___x_44_; double v___x_45_; double v___x_46_; double v___x_47_; double v___x_48_; 
v___x_41_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_42_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_43_ = lean_float_mul(v_x_40_, v___x_42_);
v___x_44_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0);
v___x_45_ = lean_float_mul(v_x_40_, v___x_44_);
v___x_46_ = lp_TensorEngine_TensorEngine_Ops_floatErf(v___x_45_);
v___x_47_ = lean_float_add(v___x_41_, v___x_46_);
v___x_48_ = lean_float_mul(v___x_43_, v___x_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___boxed(lean_object* v_x_49_){
_start:
{
double v_x_boxed_50_; double v_res_51_; lean_object* v_r_52_; 
v_x_boxed_50_ = lean_unbox_float(v_x_49_);
lean_dec_ref(v_x_49_);
v_res_51_ = lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2(v_x_boxed_50_);
v_r_52_ = lean_box_float(v_res_51_);
return v_r_52_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3(double v_x_53_){
_start:
{
double v___x_54_; double v___x_55_; double v___x_56_; double v___x_57_; double v___x_58_; 
v___x_54_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_55_ = lean_float_negate(v_x_53_);
v___x_56_ = exp(v___x_55_);
v___x_57_ = lean_float_add(v___x_54_, v___x_56_);
v___x_58_ = lean_float_div(v_x_53_, v___x_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3___boxed(lean_object* v_x_59_){
_start:
{
double v_x_boxed_60_; double v_res_61_; lean_object* v_r_62_; 
v_x_boxed_60_ = lean_unbox_float(v_x_59_);
lean_dec_ref(v_x_59_);
v_res_61_ = lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3(v_x_boxed_60_);
v_r_62_ = lean_box_float(v_res_61_);
return v_r_62_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(double v_x_63_){
_start:
{
double v___x_64_; double v___x_65_; double v___x_66_; double v___x_67_; double v___x_68_; 
v___x_64_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_65_ = lean_float_negate(v_x_63_);
v___x_66_ = exp(v___x_65_);
v___x_67_ = lean_float_add(v___x_64_, v___x_66_);
v___x_68_ = lean_float_div(v___x_64_, v___x_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4___boxed(lean_object* v_x_69_){
_start:
{
double v_x_boxed_70_; double v_res_71_; lean_object* v_r_72_; 
v_x_boxed_70_ = lean_unbox_float(v_x_69_);
lean_dec_ref(v_x_69_);
v_res_71_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(v_x_boxed_70_);
v_r_72_ = lean_box_float(v_res_71_);
return v_r_72_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_tanhAct___at___00activation_spec__5(double v_x_73_){
_start:
{
double v___x_74_; 
v___x_74_ = tanh(v_x_73_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct___at___00activation_spec__5___boxed(lean_object* v_x_75_){
_start:
{
double v_x_boxed_76_; double v_res_77_; lean_object* v_r_78_; 
v_x_boxed_76_ = lean_unbox_float(v_x_75_);
lean_dec_ref(v_x_75_);
v_res_77_ = lp_TensorEngine_TensorEngine_Ops_tanhAct___at___00activation_spec__5(v_x_boxed_76_);
v_r_78_ = lean_box_float(v_res_77_);
return v_r_78_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6(double v_x_79_){
_start:
{
double v___x_80_; uint8_t v___x_81_; 
v___x_80_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_81_ = lean_float_decLe(v_x_79_, v___x_80_);
if (v___x_81_ == 0)
{
return v_x_79_;
}
else
{
return v___x_80_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6___boxed(lean_object* v_x_82_){
_start:
{
double v_x_boxed_83_; double v_res_84_; lean_object* v_r_85_; 
v_x_boxed_83_ = lean_unbox_float(v_x_82_);
lean_dec_ref(v_x_82_);
v_res_84_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6(v_x_boxed_83_);
v_r_85_ = lean_box_float(v_res_84_);
return v_r_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_activation(lean_object* v_fn_95_, double v_x_96_){
_start:
{
lean_object* v___x_97_; uint8_t v___x_98_; 
v___x_97_ = ((lean_object*)(lp_TensorEngine_activation___closed__0));
v___x_98_ = lean_string_dec_eq(v_fn_95_, v___x_97_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; uint8_t v___x_100_; 
v___x_99_ = ((lean_object*)(lp_TensorEngine_activation___closed__1));
v___x_100_ = lean_string_dec_eq(v_fn_95_, v___x_99_);
if (v___x_100_ == 0)
{
lean_object* v___x_101_; uint8_t v___x_102_; 
v___x_101_ = ((lean_object*)(lp_TensorEngine_activation___closed__2));
v___x_102_ = lean_string_dec_eq(v_fn_95_, v___x_101_);
if (v___x_102_ == 0)
{
lean_object* v___x_103_; uint8_t v___x_104_; 
v___x_103_ = ((lean_object*)(lp_TensorEngine_activation___closed__3));
v___x_104_ = lean_string_dec_eq(v_fn_95_, v___x_103_);
if (v___x_104_ == 0)
{
lean_object* v___x_105_; uint8_t v___x_106_; 
v___x_105_ = ((lean_object*)(lp_TensorEngine_activation___closed__4));
v___x_106_ = lean_string_dec_eq(v_fn_95_, v___x_105_);
if (v___x_106_ == 0)
{
lean_object* v___x_107_; uint8_t v___x_108_; 
v___x_107_ = ((lean_object*)(lp_TensorEngine_activation___closed__5));
v___x_108_ = lean_string_dec_eq(v_fn_95_, v___x_107_);
if (v___x_108_ == 0)
{
lean_object* v___x_109_; uint8_t v___x_110_; 
v___x_109_ = ((lean_object*)(lp_TensorEngine_activation___closed__6));
v___x_110_ = lean_string_dec_eq(v_fn_95_, v___x_109_);
if (v___x_110_ == 0)
{
lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; 
v___x_111_ = ((lean_object*)(lp_TensorEngine_activation___closed__7));
v___x_112_ = lean_string_append(v___x_111_, v_fn_95_);
v___x_113_ = ((lean_object*)(lp_TensorEngine_activation___closed__8));
v___x_114_ = lean_string_append(v___x_112_, v___x_113_);
v___x_115_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_115_, 0, v___x_114_);
return v___x_115_;
}
else
{
double v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0(v_x_96_);
v___x_117_ = lean_box_float(v___x_116_);
v___x_118_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
return v___x_118_;
}
}
else
{
double v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_119_ = lp_TensorEngine_TensorEngine_Ops_relu6___at___00activation_spec__1(v_x_96_);
v___x_120_ = lean_box_float(v___x_119_);
v___x_121_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_121_, 0, v___x_120_);
return v___x_121_;
}
}
else
{
double v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2(v_x_96_);
v___x_123_ = lean_box_float(v___x_122_);
v___x_124_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
return v___x_124_;
}
}
else
{
double v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_125_ = lp_TensorEngine_TensorEngine_Ops_silu___at___00activation_spec__3(v_x_96_);
v___x_126_ = lean_box_float(v___x_125_);
v___x_127_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_127_, 0, v___x_126_);
return v___x_127_;
}
}
else
{
double v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_128_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(v_x_96_);
v___x_129_ = lean_box_float(v___x_128_);
v___x_130_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_130_, 0, v___x_129_);
return v___x_130_;
}
}
else
{
double v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = tanh(v_x_96_);
v___x_132_ = lean_box_float(v___x_131_);
v___x_133_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
return v___x_133_;
}
}
else
{
double v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_134_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00activation_spec__6(v_x_96_);
v___x_135_ = lean_box_float(v___x_134_);
v___x_136_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_136_, 0, v___x_135_);
return v___x_136_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_activation___boxed(lean_object* v_fn_137_, lean_object* v_x_138_){
_start:
{
double v_x_boxed_139_; lean_object* v_res_140_; 
v_x_boxed_139_ = lean_unbox_float(v_x_138_);
lean_dec_ref(v_x_138_);
v_res_140_ = lp_TensorEngine_activation(v_fn_137_, v_x_boxed_139_);
lean_dec_ref(v_fn_137_);
return v_res_140_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0(void){
_start:
{
lean_object* v___x_141_; double v___x_142_; 
v___x_141_ = lean_unsigned_to_nat(3u);
v___x_142_ = lean_float_of_nat(v___x_141_);
return v___x_142_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1(void){
_start:
{
double v___x_143_; double v___x_144_; 
v___x_143_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0);
v___x_144_ = lean_float_negate(v___x_143_);
return v___x_144_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2(void){
_start:
{
lean_object* v___x_145_; double v___x_146_; 
v___x_145_ = lean_unsigned_to_nat(11184811u);
v___x_146_ = lean_float_of_nat(v___x_145_);
return v___x_146_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3(void){
_start:
{
lean_object* v___x_147_; double v___x_148_; 
v___x_147_ = lean_unsigned_to_nat(67108864u);
v___x_148_ = lean_float_of_nat(v___x_147_);
return v___x_148_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4(void){
_start:
{
double v___x_149_; double v___x_150_; double v___x_151_; 
v___x_149_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__3);
v___x_150_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__2);
v___x_151_ = lean_float_div(v___x_150_, v___x_149_);
return v___x_151_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0(double v_dy_152_, double v_x_153_){
_start:
{
double v___x_154_; double v___x_155_; uint8_t v___x_156_; 
v___x_154_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__0);
v___x_155_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__1);
v___x_156_ = lean_float_decLt(v___x_155_, v_x_153_);
if (v___x_156_ == 0)
{
double v___x_157_; 
v___x_157_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
return v___x_157_;
}
else
{
uint8_t v___x_158_; 
v___x_158_ = lean_float_decLt(v_x_153_, v___x_154_);
if (v___x_158_ == 0)
{
double v___x_159_; 
v___x_159_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
return v___x_159_;
}
else
{
double v___x_160_; double v___x_161_; 
v___x_160_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___closed__4);
v___x_161_ = lean_float_mul(v_dy_152_, v___x_160_);
return v___x_161_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0___boxed(lean_object* v_dy_162_, lean_object* v_x_163_){
_start:
{
double v_dy_boxed_164_; double v_x_boxed_165_; double v_res_166_; lean_object* v_r_167_; 
v_dy_boxed_164_ = lean_unbox_float(v_dy_162_);
lean_dec_ref(v_dy_162_);
v_x_boxed_165_ = lean_unbox_float(v_x_163_);
lean_dec_ref(v_x_163_);
v_res_166_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0(v_dy_boxed_164_, v_x_boxed_165_);
v_r_167_ = lean_box_float(v_res_166_);
return v_r_167_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1(double v_dy_168_, double v_x_169_){
_start:
{
double v___x_170_; uint8_t v___x_171_; 
v___x_170_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_171_ = lean_float_decLt(v___x_170_, v_x_169_);
if (v___x_171_ == 0)
{
return v___x_170_;
}
else
{
double v___x_172_; uint8_t v___x_173_; 
v___x_172_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__0);
v___x_173_ = lean_float_decLt(v_x_169_, v___x_172_);
if (v___x_173_ == 0)
{
return v___x_170_;
}
else
{
return v_dy_168_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1___boxed(lean_object* v_dy_174_, lean_object* v_x_175_){
_start:
{
double v_dy_boxed_176_; double v_x_boxed_177_; double v_res_178_; lean_object* v_r_179_; 
v_dy_boxed_176_ = lean_unbox_float(v_dy_174_);
lean_dec_ref(v_dy_174_);
v_x_boxed_177_ = lean_unbox_float(v_x_175_);
lean_dec_ref(v_x_175_);
v_res_178_ = lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1(v_dy_boxed_176_, v_x_boxed_177_);
v_r_179_ = lean_box_float(v_res_178_);
return v_r_179_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0(void){
_start:
{
double v___x_180_; double v___x_181_; 
v___x_180_ = lp_TensorEngine_TensorEngine_Ops_floatPi;
v___x_181_ = sqrt(v___x_180_);
return v___x_181_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1(void){
_start:
{
double v___x_182_; double v___x_183_; double v___x_184_; 
v___x_182_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__0);
v___x_183_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__2);
v___x_184_ = lean_float_div(v___x_183_, v___x_182_);
return v___x_184_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2(void){
_start:
{
double v___x_185_; double v___x_186_; double v___x_187_; 
v___x_185_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0);
v___x_186_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1, &lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__1);
v___x_187_ = lean_float_mul(v___x_186_, v___x_185_);
return v___x_187_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3(void){
_start:
{
double v___x_188_; double v___x_189_; double v___x_190_; 
v___x_188_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_189_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2, &lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__2);
v___x_190_ = lean_float_mul(v___x_189_, v___x_188_);
return v___x_190_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4(void){
_start:
{
double v___x_191_; double v___x_192_; 
v___x_191_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_192_ = lean_float_negate(v___x_191_);
return v___x_192_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2(double v_dy_193_, double v_x_194_){
_start:
{
double v___x_195_; double v___x_196_; double v___x_197_; double v___x_198_; double v___x_199_; double v___x_200_; double v___x_201_; double v___x_202_; double v___x_203_; double v___x_204_; double v___x_205_; double v___x_206_; double v___x_207_; double v___x_208_; double v___x_209_; double v___x_210_; 
v___x_195_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_196_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_197_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_gelu___at___00activation_spec__2___closed__0);
v___x_198_ = lean_float_mul(v_x_194_, v___x_197_);
v___x_199_ = lp_TensorEngine_TensorEngine_Ops_floatErf(v___x_198_);
v___x_200_ = lean_float_add(v___x_195_, v___x_199_);
v___x_201_ = lean_float_mul(v___x_196_, v___x_200_);
v___x_202_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3, &lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__3);
v___x_203_ = lean_float_mul(v_x_194_, v_x_194_);
v___x_204_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4, &lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___closed__4);
v___x_205_ = lean_float_mul(v___x_203_, v___x_204_);
v___x_206_ = exp(v___x_205_);
v___x_207_ = lean_float_mul(v___x_202_, v___x_206_);
v___x_208_ = lean_float_mul(v_x_194_, v___x_207_);
v___x_209_ = lean_float_add(v___x_201_, v___x_208_);
v___x_210_ = lean_float_mul(v_dy_193_, v___x_209_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2___boxed(lean_object* v_dy_211_, lean_object* v_x_212_){
_start:
{
double v_dy_boxed_213_; double v_x_boxed_214_; double v_res_215_; lean_object* v_r_216_; 
v_dy_boxed_213_ = lean_unbox_float(v_dy_211_);
lean_dec_ref(v_dy_211_);
v_x_boxed_214_ = lean_unbox_float(v_x_212_);
lean_dec_ref(v_x_212_);
v_res_215_ = lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2(v_dy_boxed_213_, v_x_boxed_214_);
v_r_216_ = lean_box_float(v_res_215_);
return v_r_216_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5(double v_dy_217_, double v_x_218_){
_start:
{
double v___x_219_; double v___x_220_; double v___x_221_; double v___x_222_; double v___x_223_; 
v___x_219_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_220_ = tanh(v_x_218_);
v___x_221_ = lean_float_mul(v___x_220_, v___x_220_);
v___x_222_ = lean_float_sub(v___x_219_, v___x_221_);
v___x_223_ = lean_float_mul(v_dy_217_, v___x_222_);
return v___x_223_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5___boxed(lean_object* v_dy_224_, lean_object* v_x_225_){
_start:
{
double v_dy_boxed_226_; double v_x_boxed_227_; double v_res_228_; lean_object* v_r_229_; 
v_dy_boxed_226_ = lean_unbox_float(v_dy_224_);
lean_dec_ref(v_dy_224_);
v_x_boxed_227_ = lean_unbox_float(v_x_225_);
lean_dec_ref(v_x_225_);
v_res_228_ = lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5(v_dy_boxed_226_, v_x_boxed_227_);
v_r_229_ = lean_box_float(v_res_228_);
return v_r_229_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6(double v_dy_230_, double v_x_231_){
_start:
{
double v___x_232_; uint8_t v___x_233_; 
v___x_232_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_233_ = lean_float_decLt(v___x_232_, v_x_231_);
if (v___x_233_ == 0)
{
return v___x_232_;
}
else
{
return v_dy_230_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6___boxed(lean_object* v_dy_234_, lean_object* v_x_235_){
_start:
{
double v_dy_boxed_236_; double v_x_boxed_237_; double v_res_238_; lean_object* v_r_239_; 
v_dy_boxed_236_ = lean_unbox_float(v_dy_234_);
lean_dec_ref(v_dy_234_);
v_x_boxed_237_ = lean_unbox_float(v_x_235_);
lean_dec_ref(v_x_235_);
v_res_238_ = lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6(v_dy_boxed_236_, v_x_boxed_237_);
v_r_239_ = lean_box_float(v_res_238_);
return v_r_239_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3(double v_dy_240_, double v_x_241_){
_start:
{
double v___x_242_; double v___x_243_; double v___x_244_; double v___x_245_; double v___x_246_; double v___x_247_; double v___x_248_; 
v___x_242_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(v_x_241_);
v___x_243_ = lean_float_mul(v_dy_240_, v___x_242_);
v___x_244_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_245_ = lean_float_sub(v___x_244_, v___x_242_);
v___x_246_ = lean_float_mul(v_x_241_, v___x_245_);
v___x_247_ = lean_float_add(v___x_244_, v___x_246_);
v___x_248_ = lean_float_mul(v___x_243_, v___x_247_);
return v___x_248_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3___boxed(lean_object* v_dy_249_, lean_object* v_x_250_){
_start:
{
double v_dy_boxed_251_; double v_x_boxed_252_; double v_res_253_; lean_object* v_r_254_; 
v_dy_boxed_251_ = lean_unbox_float(v_dy_249_);
lean_dec_ref(v_dy_249_);
v_x_boxed_252_ = lean_unbox_float(v_x_250_);
lean_dec_ref(v_x_250_);
v_res_253_ = lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3(v_dy_boxed_251_, v_x_boxed_252_);
v_r_254_ = lean_box_float(v_res_253_);
return v_r_254_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4(double v_dy_255_, double v_x_256_){
_start:
{
double v___x_257_; double v___x_258_; double v___x_259_; double v___x_260_; double v___x_261_; 
v___x_257_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_258_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___at___00activation_spec__4(v_x_256_);
v___x_259_ = lean_float_sub(v___x_257_, v___x_258_);
v___x_260_ = lean_float_mul(v_dy_255_, v___x_259_);
v___x_261_ = lean_float_mul(v___x_260_, v___x_258_);
return v___x_261_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4___boxed(lean_object* v_dy_262_, lean_object* v_x_263_){
_start:
{
double v_dy_boxed_264_; double v_x_boxed_265_; double v_res_266_; lean_object* v_r_267_; 
v_dy_boxed_264_ = lean_unbox_float(v_dy_262_);
lean_dec_ref(v_dy_262_);
v_x_boxed_265_ = lean_unbox_float(v_x_263_);
lean_dec_ref(v_x_263_);
v_res_266_ = lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4(v_dy_boxed_264_, v_x_boxed_265_);
v_r_267_ = lean_box_float(v_res_266_);
return v_r_267_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_activationVjp(lean_object* v_fn_268_, double v_dy_269_, double v_x_270_){
_start:
{
lean_object* v___x_271_; uint8_t v___x_272_; 
v___x_271_ = ((lean_object*)(lp_TensorEngine_activation___closed__0));
v___x_272_ = lean_string_dec_eq(v_fn_268_, v___x_271_);
if (v___x_272_ == 0)
{
lean_object* v___x_273_; uint8_t v___x_274_; 
v___x_273_ = ((lean_object*)(lp_TensorEngine_activation___closed__1));
v___x_274_ = lean_string_dec_eq(v_fn_268_, v___x_273_);
if (v___x_274_ == 0)
{
lean_object* v___x_275_; uint8_t v___x_276_; 
v___x_275_ = ((lean_object*)(lp_TensorEngine_activation___closed__2));
v___x_276_ = lean_string_dec_eq(v_fn_268_, v___x_275_);
if (v___x_276_ == 0)
{
lean_object* v___x_277_; uint8_t v___x_278_; 
v___x_277_ = ((lean_object*)(lp_TensorEngine_activation___closed__3));
v___x_278_ = lean_string_dec_eq(v_fn_268_, v___x_277_);
if (v___x_278_ == 0)
{
lean_object* v___x_279_; uint8_t v___x_280_; 
v___x_279_ = ((lean_object*)(lp_TensorEngine_activation___closed__4));
v___x_280_ = lean_string_dec_eq(v_fn_268_, v___x_279_);
if (v___x_280_ == 0)
{
lean_object* v___x_281_; uint8_t v___x_282_; 
v___x_281_ = ((lean_object*)(lp_TensorEngine_activation___closed__5));
v___x_282_ = lean_string_dec_eq(v_fn_268_, v___x_281_);
if (v___x_282_ == 0)
{
lean_object* v___x_283_; uint8_t v___x_284_; 
v___x_283_ = ((lean_object*)(lp_TensorEngine_activation___closed__6));
v___x_284_ = lean_string_dec_eq(v_fn_268_, v___x_283_);
if (v___x_284_ == 0)
{
lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_288_; lean_object* v___x_289_; 
v___x_285_ = ((lean_object*)(lp_TensorEngine_activation___closed__7));
v___x_286_ = lean_string_append(v___x_285_, v_fn_268_);
v___x_287_ = ((lean_object*)(lp_TensorEngine_activation___closed__8));
v___x_288_ = lean_string_append(v___x_286_, v___x_287_);
v___x_289_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_289_, 0, v___x_288_);
return v___x_289_;
}
else
{
double v___x_290_; lean_object* v___x_291_; lean_object* v___x_292_; 
v___x_290_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___at___00activationVjp_spec__0(v_dy_269_, v_x_270_);
v___x_291_ = lean_box_float(v___x_290_);
v___x_292_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_292_, 0, v___x_291_);
return v___x_292_;
}
}
else
{
double v___x_293_; lean_object* v___x_294_; lean_object* v___x_295_; 
v___x_293_ = lp_TensorEngine_TensorEngine_Ops_relu6Vjp___at___00activationVjp_spec__1(v_dy_269_, v_x_270_);
v___x_294_ = lean_box_float(v___x_293_);
v___x_295_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_295_, 0, v___x_294_);
return v___x_295_;
}
}
else
{
double v___x_296_; lean_object* v___x_297_; lean_object* v___x_298_; 
v___x_296_ = lp_TensorEngine_TensorEngine_Ops_geluVjp___at___00activationVjp_spec__2(v_dy_269_, v_x_270_);
v___x_297_ = lean_box_float(v___x_296_);
v___x_298_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_298_, 0, v___x_297_);
return v___x_298_;
}
}
else
{
double v___x_299_; lean_object* v___x_300_; lean_object* v___x_301_; 
v___x_299_ = lp_TensorEngine_TensorEngine_Ops_siluVjp___at___00activationVjp_spec__3(v_dy_269_, v_x_270_);
v___x_300_ = lean_box_float(v___x_299_);
v___x_301_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_301_, 0, v___x_300_);
return v___x_301_;
}
}
else
{
double v___x_302_; lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_302_ = lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___at___00activationVjp_spec__4(v_dy_269_, v_x_270_);
v___x_303_ = lean_box_float(v___x_302_);
v___x_304_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_304_, 0, v___x_303_);
return v___x_304_;
}
}
else
{
double v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; 
v___x_305_ = lp_TensorEngine_TensorEngine_Ops_tanhVjp___at___00activationVjp_spec__5(v_dy_269_, v_x_270_);
v___x_306_ = lean_box_float(v___x_305_);
v___x_307_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_307_, 0, v___x_306_);
return v___x_307_;
}
}
else
{
double v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; 
v___x_308_ = lp_TensorEngine_TensorEngine_Ops_reluVjp___at___00activationVjp_spec__6(v_dy_269_, v_x_270_);
v___x_309_ = lean_box_float(v___x_308_);
v___x_310_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_310_, 0, v___x_309_);
return v___x_310_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_activationVjp___boxed(lean_object* v_fn_311_, lean_object* v_dy_312_, lean_object* v_x_313_){
_start:
{
double v_dy_boxed_314_; double v_x_boxed_315_; lean_object* v_res_316_; 
v_dy_boxed_314_ = lean_unbox_float(v_dy_312_);
lean_dec_ref(v_dy_312_);
v_x_boxed_315_ = lean_unbox_float(v_x_313_);
lean_dec_ref(v_x_313_);
v_res_316_ = lp_TensorEngine_activationVjp(v_fn_311_, v_dy_boxed_314_, v_x_boxed_315_);
lean_dec_ref(v_fn_311_);
return v_res_316_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4(double v_dy_317_, double v_a_318_, double v_b_319_){
_start:
{
double v___x_320_; double v___x_321_; 
v___x_320_ = lean_float_sub(v_b_319_, v_a_318_);
v___x_321_ = lean_float_mul(v_dy_317_, v___x_320_);
return v___x_321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4___boxed(lean_object* v_dy_322_, lean_object* v_a_323_, lean_object* v_b_324_){
_start:
{
double v_dy_boxed_325_; double v_a_boxed_326_; double v_b_boxed_327_; double v_res_328_; lean_object* v_r_329_; 
v_dy_boxed_325_ = lean_unbox_float(v_dy_322_);
lean_dec_ref(v_dy_322_);
v_a_boxed_326_ = lean_unbox_float(v_a_323_);
lean_dec_ref(v_a_323_);
v_b_boxed_327_ = lean_unbox_float(v_b_324_);
lean_dec_ref(v_b_324_);
v_res_328_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4(v_dy_boxed_325_, v_a_boxed_326_, v_b_boxed_327_);
v_r_329_ = lean_box_float(v_res_328_);
return v_r_329_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpB___at___00run_spec__5(double v_dy_330_, double v_w_331_){
_start:
{
double v___x_332_; 
v___x_332_ = lean_float_mul(v_dy_330_, v_w_331_);
return v___x_332_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB___at___00run_spec__5___boxed(lean_object* v_dy_333_, lean_object* v_w_334_){
_start:
{
double v_dy_boxed_335_; double v_w_boxed_336_; double v_res_337_; lean_object* v_r_338_; 
v_dy_boxed_335_ = lean_unbox_float(v_dy_333_);
lean_dec_ref(v_dy_333_);
v_w_boxed_336_ = lean_unbox_float(v_w_334_);
lean_dec_ref(v_w_334_);
v_res_337_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpB___at___00run_spec__5(v_dy_boxed_335_, v_w_boxed_336_);
v_r_338_ = lean_box_float(v_res_337_);
return v_r_338_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6(double v_dy_339_, double v_w_340_){
_start:
{
double v___x_341_; double v___x_342_; double v___x_343_; 
v___x_341_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_342_ = lean_float_sub(v___x_341_, v_w_340_);
v___x_343_ = lean_float_mul(v_dy_339_, v___x_342_);
return v___x_343_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6___boxed(lean_object* v_dy_344_, lean_object* v_w_345_){
_start:
{
double v_dy_boxed_346_; double v_w_boxed_347_; double v_res_348_; lean_object* v_r_349_; 
v_dy_boxed_346_ = lean_unbox_float(v_dy_344_);
lean_dec_ref(v_dy_344_);
v_w_boxed_347_ = lean_unbox_float(v_w_345_);
lean_dec_ref(v_w_345_);
v_res_348_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6(v_dy_boxed_346_, v_w_boxed_347_);
v_r_349_ = lean_box_float(v_res_348_);
return v_r_349_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7(double v_a_350_, double v_b_351_, double v_w_352_){
_start:
{
double v___y_354_; double v___x_365_; uint8_t v___x_366_; 
v___x_365_ = lean_float_negate(v_w_352_);
v___x_366_ = lean_float_decLe(v_w_352_, v___x_365_);
if (v___x_366_ == 0)
{
v___y_354_ = v_w_352_;
goto v___jp_353_;
}
else
{
v___y_354_ = v___x_365_;
goto v___jp_353_;
}
v___jp_353_:
{
double v___x_355_; double v___x_356_; uint8_t v___x_357_; 
v___x_355_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_356_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__3);
v___x_357_ = lean_float_decLt(v___y_354_, v___x_356_);
if (v___x_357_ == 0)
{
double v___x_358_; double v___x_359_; double v___x_360_; double v___x_361_; 
v___x_358_ = lean_float_sub(v_b_351_, v_a_350_);
v___x_359_ = lean_float_sub(v___x_355_, v_w_352_);
v___x_360_ = lean_float_mul(v___x_358_, v___x_359_);
v___x_361_ = lean_float_sub(v_b_351_, v___x_360_);
return v___x_361_;
}
else
{
double v___x_362_; double v___x_363_; double v___x_364_; 
v___x_362_ = lean_float_sub(v_b_351_, v_a_350_);
v___x_363_ = lean_float_mul(v_w_352_, v___x_362_);
v___x_364_ = lean_float_add(v_a_350_, v___x_363_);
return v___x_364_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7___boxed(lean_object* v_a_367_, lean_object* v_b_368_, lean_object* v_w_369_){
_start:
{
double v_a_boxed_370_; double v_b_boxed_371_; double v_w_boxed_372_; double v_res_373_; lean_object* v_r_374_; 
v_a_boxed_370_ = lean_unbox_float(v_a_367_);
lean_dec_ref(v_a_367_);
v_b_boxed_371_ = lean_unbox_float(v_b_368_);
lean_dec_ref(v_b_368_);
v_w_boxed_372_ = lean_unbox_float(v_w_369_);
lean_dec_ref(v_w_369_);
v_res_373_ = lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7(v_a_boxed_370_, v_b_boxed_371_, v_w_boxed_372_);
v_r_374_ = lean_box_float(v_res_373_);
return v_r_374_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13(double v_x_375_, double v_branch_376_, double v_factor_377_){
_start:
{
double v___x_378_; double v___x_379_; 
v___x_378_ = lean_float_mul(v_factor_377_, v_branch_376_);
v___x_379_ = lean_float_add(v_x_375_, v___x_378_);
return v___x_379_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13___boxed(lean_object* v_x_380_, lean_object* v_branch_381_, lean_object* v_factor_382_){
_start:
{
double v_x_boxed_383_; double v_branch_boxed_384_; double v_factor_boxed_385_; double v_res_386_; lean_object* v_r_387_; 
v_x_boxed_383_ = lean_unbox_float(v_x_380_);
lean_dec_ref(v_x_380_);
v_branch_boxed_384_ = lean_unbox_float(v_branch_381_);
lean_dec_ref(v_branch_381_);
v_factor_boxed_385_ = lean_unbox_float(v_factor_382_);
lean_dec_ref(v_factor_382_);
v_res_386_ = lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13(v_x_boxed_383_, v_branch_boxed_384_, v_factor_boxed_385_);
v_r_387_ = lean_box_float(v_res_386_);
return v_r_387_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_offsetBy___at___00run_spec__14(double v_x_388_, double v_c_389_){
_start:
{
double v___x_390_; 
v___x_390_ = lean_float_add(v_x_388_, v_c_389_);
return v___x_390_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy___at___00run_spec__14___boxed(lean_object* v_x_391_, lean_object* v_c_392_){
_start:
{
double v_x_boxed_393_; double v_c_boxed_394_; double v_res_395_; lean_object* v_r_396_; 
v_x_boxed_393_ = lean_unbox_float(v_x_391_);
lean_dec_ref(v_x_391_);
v_c_boxed_394_ = lean_unbox_float(v_c_392_);
lean_dec_ref(v_c_392_);
v_res_395_ = lp_TensorEngine_TensorEngine_Ops_offsetBy___at___00run_spec__14(v_x_boxed_393_, v_c_boxed_394_);
v_r_396_ = lean_box_float(v_res_395_);
return v_r_396_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_mulElem___at___00run_spec__15(double v_a_397_, double v_b_398_){
_start:
{
double v___x_399_; 
v___x_399_ = lean_float_mul(v_a_397_, v_b_398_);
return v___x_399_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem___at___00run_spec__15___boxed(lean_object* v_a_400_, lean_object* v_b_401_){
_start:
{
double v_a_boxed_402_; double v_b_boxed_403_; double v_res_404_; lean_object* v_r_405_; 
v_a_boxed_402_ = lean_unbox_float(v_a_400_);
lean_dec_ref(v_a_400_);
v_b_boxed_403_ = lean_unbox_float(v_b_401_);
lean_dec_ref(v_b_401_);
v_res_404_ = lp_TensorEngine_TensorEngine_Ops_mulElem___at___00run_spec__15(v_a_boxed_402_, v_b_boxed_403_);
v_r_405_ = lean_box_float(v_res_404_);
return v_r_405_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_scaleBy___at___00run_spec__16(double v_x_406_, double v_k_407_){
_start:
{
double v___x_408_; 
v___x_408_ = lean_float_mul(v_x_406_, v_k_407_);
return v___x_408_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy___at___00run_spec__16___boxed(lean_object* v_x_409_, lean_object* v_k_410_){
_start:
{
double v_x_boxed_411_; double v_k_boxed_412_; double v_res_413_; lean_object* v_r_414_; 
v_x_boxed_411_ = lean_unbox_float(v_x_409_);
lean_dec_ref(v_x_409_);
v_k_boxed_412_ = lean_unbox_float(v_k_410_);
lean_dec_ref(v_k_410_);
v_res_413_ = lp_TensorEngine_TensorEngine_Ops_scaleBy___at___00run_spec__16(v_x_boxed_411_, v_k_boxed_412_);
v_r_414_ = lean_box_float(v_res_413_);
return v_r_414_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainMul___at___00run_spec__17(double v_x_415_, double v_w_416_){
_start:
{
double v___x_417_; 
v___x_417_ = lean_float_mul(v_x_415_, v_w_416_);
return v___x_417_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul___at___00run_spec__17___boxed(lean_object* v_x_418_, lean_object* v_w_419_){
_start:
{
double v_x_boxed_420_; double v_w_boxed_421_; double v_res_422_; lean_object* v_r_423_; 
v_x_boxed_420_ = lean_unbox_float(v_x_418_);
lean_dec_ref(v_x_418_);
v_w_boxed_421_ = lean_unbox_float(v_w_419_);
lean_dec_ref(v_w_419_);
v_res_422_ = lp_TensorEngine_TensorEngine_Ops_gainMul___at___00run_spec__17(v_x_boxed_420_, v_w_boxed_421_);
v_r_423_ = lean_box_float(v_res_422_);
return v_r_423_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasAdd___at___00run_spec__18(double v_x_424_, double v_b_425_){
_start:
{
double v___x_426_; 
v___x_426_ = lean_float_add(v_x_424_, v_b_425_);
return v___x_426_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd___at___00run_spec__18___boxed(lean_object* v_x_427_, lean_object* v_b_428_){
_start:
{
double v_x_boxed_429_; double v_b_boxed_430_; double v_res_431_; lean_object* v_r_432_; 
v_x_boxed_429_ = lean_unbox_float(v_x_427_);
lean_dec_ref(v_x_427_);
v_b_boxed_430_ = lean_unbox_float(v_b_428_);
lean_dec_ref(v_b_428_);
v_res_431_ = lp_TensorEngine_TensorEngine_Ops_biasAdd___at___00run_spec__18(v_x_boxed_429_, v_b_boxed_430_);
v_r_432_ = lean_box_float(v_res_431_);
return v_r_432_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11(lean_object* v_f_433_, double v_x_434_, lean_object* v_x_435_){
_start:
{
if (lean_obj_tag(v_x_435_) == 0)
{
lean_dec_ref(v_f_433_);
return v_x_434_;
}
else
{
lean_object* v_head_436_; lean_object* v_tail_437_; lean_object* v___x_438_; double v___x_439_; double v___x_440_; 
v_head_436_ = lean_ctor_get(v_x_435_, 0);
lean_inc(v_head_436_);
v_tail_437_ = lean_ctor_get(v_x_435_, 1);
lean_inc(v_tail_437_);
lean_dec_ref_known(v_x_435_, 2);
lean_inc_ref(v_f_433_);
v___x_438_ = lean_apply_1(v_f_433_, v_head_436_);
v___x_439_ = lean_unbox_float(v___x_438_);
lean_dec_ref(v___x_438_);
v___x_440_ = lean_float_add(v_x_434_, v___x_439_);
v_x_434_ = v___x_440_;
v_x_435_ = v_tail_437_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11___boxed(lean_object* v_f_442_, lean_object* v_x_443_, lean_object* v_x_444_){
_start:
{
double v_x_17625__boxed_445_; double v_res_446_; lean_object* v_r_447_; 
v_x_17625__boxed_445_ = lean_unbox_float(v_x_443_);
lean_dec_ref(v_x_443_);
v_res_446_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11(v_f_442_, v_x_17625__boxed_445_, v_x_444_);
v_r_447_ = lean_box_float(v_res_446_);
return v_r_447_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(lean_object* v_n_448_, lean_object* v_f_449_){
_start:
{
double v___x_450_; lean_object* v___x_451_; double v___x_452_; 
v___x_450_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__4);
v___x_451_ = l_List_finRange(v_n_448_);
v___x_452_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0_spec__11(v_f_449_, v___x_450_, v___x_451_);
return v___x_452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0___boxed(lean_object* v_n_453_, lean_object* v_f_454_){
_start:
{
double v_res_455_; lean_object* v_r_456_; 
v_res_455_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_n_453_, v_f_454_);
v_r_456_ = lean_box_float(v_res_455_);
return v_r_456_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0(lean_object* v_dy_457_, lean_object* v_j_458_, lean_object* v_x_459_, lean_object* v_c_460_){
_start:
{
lean_object* v___x_461_; lean_object* v___x_462_; double v___x_463_; double v___x_464_; double v___x_465_; 
lean_inc(v_j_458_);
lean_inc(v_c_460_);
v___x_461_ = lean_apply_2(v_dy_457_, v_c_460_, v_j_458_);
v___x_462_ = lean_apply_2(v_x_459_, v_c_460_, v_j_458_);
v___x_463_ = lean_unbox_float(v___x_461_);
lean_dec_ref(v___x_461_);
v___x_464_ = lean_unbox_float(v___x_462_);
lean_dec_ref(v___x_462_);
v___x_465_ = lean_float_mul(v___x_463_, v___x_464_);
return v___x_465_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0___boxed(lean_object* v_dy_466_, lean_object* v_j_467_, lean_object* v_x_468_, lean_object* v_c_469_){
_start:
{
double v_res_470_; lean_object* v_r_471_; 
v_res_470_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0(v_dy_466_, v_j_467_, v_x_468_, v_c_469_);
v_r_471_ = lean_box_float(v_res_470_);
return v_r_471_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg(lean_object* v_K_472_, lean_object* v_dy_473_, lean_object* v_x_474_, lean_object* v_j_475_){
_start:
{
lean_object* v___f_476_; double v___x_477_; 
v___f_476_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___lam__0___boxed), 4, 3);
lean_closure_set(v___f_476_, 0, v_dy_473_);
lean_closure_set(v___f_476_, 1, v_j_475_);
lean_closure_set(v___f_476_, 2, v_x_474_);
v___x_477_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_K_472_, v___f_476_);
return v___x_477_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg___boxed(lean_object* v_K_478_, lean_object* v_dy_479_, lean_object* v_x_480_, lean_object* v_j_481_){
_start:
{
double v_res_482_; lean_object* v_r_483_; 
v_res_482_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg(v_K_478_, v_dy_479_, v_x_480_, v_j_481_);
v_r_483_ = lean_box_float(v_res_482_);
return v_r_483_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_484_, lean_object* v_fst_485_, lean_object* v_fst_486_, lean_object* v___y_487_){
_start:
{
double v___x_488_; 
v___x_488_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg(v_fst_484_, v_fst_485_, v_fst_486_, v___y_487_);
return v___x_488_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_489_, lean_object* v_fst_490_, lean_object* v_fst_491_, lean_object* v___y_492_){
_start:
{
double v_res_493_; lean_object* v_r_494_; 
v_res_493_ = lp_TensorEngine_run___lam__0(v_fst_489_, v_fst_490_, v_fst_491_, v___y_492_);
v_r_494_ = lean_box_float(v_res_493_);
return v_r_494_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0(lean_object* v_dy_495_, lean_object* v_j_496_, lean_object* v_c_497_){
_start:
{
lean_object* v___x_498_; double v___x_499_; 
v___x_498_ = lean_apply_2(v_dy_495_, v_c_497_, v_j_496_);
v___x_499_ = lean_unbox_float(v___x_498_);
lean_dec_ref(v___x_498_);
return v___x_499_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0___boxed(lean_object* v_dy_500_, lean_object* v_j_501_, lean_object* v_c_502_){
_start:
{
double v_res_503_; lean_object* v_r_504_; 
v_res_503_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0(v_dy_500_, v_j_501_, v_c_502_);
v_r_504_ = lean_box_float(v_res_503_);
return v_r_504_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg(lean_object* v_K_505_, lean_object* v_dy_506_, lean_object* v_j_507_){
_start:
{
lean_object* v___f_508_; double v___x_509_; 
v___f_508_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_508_, 0, v_dy_506_);
lean_closure_set(v___f_508_, 1, v_j_507_);
v___x_509_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_K_505_, v___f_508_);
return v___x_509_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg___boxed(lean_object* v_K_510_, lean_object* v_dy_511_, lean_object* v_j_512_){
_start:
{
double v_res_513_; lean_object* v_r_514_; 
v_res_513_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg(v_K_510_, v_dy_511_, v_j_512_);
v_r_514_ = lean_box_float(v_res_513_);
return v_r_514_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v_fst_515_, lean_object* v_fst_516_, lean_object* v___y_517_){
_start:
{
double v___x_518_; 
v___x_518_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg(v_fst_515_, v_fst_516_, v___y_517_);
return v___x_518_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v_fst_519_, lean_object* v_fst_520_, lean_object* v___y_521_){
_start:
{
double v_res_522_; lean_object* v_r_523_; 
v_res_522_ = lp_TensorEngine_run___lam__1(v_fst_519_, v_fst_520_, v___y_521_);
v_r_523_ = lean_box_float(v_res_522_);
return v_r_523_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0(lean_object* v_dy_524_, lean_object* v_j_525_, lean_object* v_c_526_){
_start:
{
lean_object* v___x_527_; double v___x_528_; 
v___x_527_ = lean_apply_2(v_dy_524_, v_j_525_, v_c_526_);
v___x_528_ = lean_unbox_float(v___x_527_);
lean_dec_ref(v___x_527_);
return v___x_528_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0___boxed(lean_object* v_dy_529_, lean_object* v_j_530_, lean_object* v_c_531_){
_start:
{
double v_res_532_; lean_object* v_r_533_; 
v_res_532_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0(v_dy_529_, v_j_530_, v_c_531_);
v_r_533_ = lean_box_float(v_res_532_);
return v_r_533_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg(lean_object* v_K_534_, lean_object* v_dy_535_, lean_object* v_j_536_){
_start:
{
lean_object* v___f_537_; double v___x_538_; 
v___f_537_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_537_, 0, v_dy_535_);
lean_closure_set(v___f_537_, 1, v_j_536_);
v___x_538_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_K_534_, v___f_537_);
return v___x_538_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg___boxed(lean_object* v_K_539_, lean_object* v_dy_540_, lean_object* v_j_541_){
_start:
{
double v_res_542_; lean_object* v_r_543_; 
v_res_542_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg(v_K_539_, v_dy_540_, v_j_541_);
v_r_543_ = lean_box_float(v_res_542_);
return v_r_543_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object* v_fst_544_, lean_object* v_fst_545_, lean_object* v___y_546_){
_start:
{
double v___x_547_; 
v___x_547_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg(v_fst_544_, v_fst_545_, v___y_546_);
return v___x_547_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object* v_fst_548_, lean_object* v_fst_549_, lean_object* v___y_550_){
_start:
{
double v_res_551_; lean_object* v_r_552_; 
v_res_551_ = lp_TensorEngine_run___lam__2(v_fst_548_, v_fst_549_, v___y_550_);
v_r_552_ = lean_box_float(v_res_551_);
return v_r_552_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object* v_fst_553_, lean_object* v___y_554_, lean_object* v___y_555_){
_start:
{
lean_object* v___x_556_; double v___x_557_; 
v___x_556_ = lean_apply_1(v_fst_553_, v___y_554_);
v___x_557_ = lean_unbox_float(v___x_556_);
lean_dec_ref(v___x_556_);
return v___x_557_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object* v_fst_558_, lean_object* v___y_559_, lean_object* v___y_560_){
_start:
{
double v_res_561_; lean_object* v_r_562_; 
v_res_561_ = lp_TensorEngine_run___lam__3(v_fst_558_, v___y_559_, v___y_560_);
lean_dec(v___y_560_);
v_r_562_ = lean_box_float(v_res_561_);
return v_r_562_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object* v_fst_563_, lean_object* v_fst_564_, lean_object* v_fst_565_, lean_object* v___y_566_){
_start:
{
lean_object* v___x_567_; double v___x_568_; 
v___x_567_ = l_Fin_addCases___redArg(v_fst_563_, v_fst_564_, v_fst_565_, v___y_566_);
v___x_568_ = lean_unbox_float(v___x_567_);
lean_dec(v___x_567_);
return v___x_568_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object* v_fst_569_, lean_object* v_fst_570_, lean_object* v_fst_571_, lean_object* v___y_572_){
_start:
{
double v_res_573_; lean_object* v_r_574_; 
v_res_573_ = lp_TensorEngine_run___lam__4(v_fst_569_, v_fst_570_, v_fst_571_, v___y_572_);
lean_dec(v_fst_569_);
v_r_574_ = lean_box_float(v_res_573_);
return v_r_574_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5(lean_object* v_fst_575_, lean_object* v___x_576_, lean_object* v_fst_577_, lean_object* v_i_578_){
_start:
{
lean_object* v___x_579_; uint8_t v___x_580_; 
v___x_579_ = lean_array_get_size(v_fst_575_);
v___x_580_ = lean_nat_dec_lt(v_i_578_, v___x_579_);
if (v___x_580_ == 0)
{
lean_object* v___x_581_; 
v___x_581_ = lean_nat_mod(v___x_576_, v_fst_577_);
return v___x_581_;
}
else
{
lean_object* v___x_582_; lean_object* v___x_583_; 
v___x_582_ = lean_array_fget_borrowed(v_fst_575_, v_i_578_);
v___x_583_ = lean_nat_mod(v___x_582_, v_fst_577_);
return v___x_583_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object* v_fst_584_, lean_object* v___x_585_, lean_object* v_fst_586_, lean_object* v_i_587_){
_start:
{
lean_object* v_res_588_; 
v_res_588_ = lp_TensorEngine_run___lam__5(v_fst_584_, v___x_585_, v_fst_586_, v_i_587_);
lean_dec(v_i_587_);
lean_dec(v_fst_586_);
lean_dec(v___x_585_);
lean_dec_ref(v_fst_584_);
return v_res_588_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__6(lean_object* v_fst_589_, lean_object* v_fst_590_, lean_object* v_fst_591_, lean_object* v_i_592_){
_start:
{
lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; double v___x_596_; double v___x_597_; double v___x_598_; double v___x_599_; 
lean_inc_n(v_i_592_, 2);
v___x_593_ = lean_apply_1(v_fst_589_, v_i_592_);
v___x_594_ = lean_apply_1(v_fst_590_, v_i_592_);
v___x_595_ = lean_apply_1(v_fst_591_, v_i_592_);
v___x_596_ = lean_unbox_float(v___x_593_);
lean_dec_ref(v___x_593_);
v___x_597_ = lean_unbox_float(v___x_594_);
lean_dec_ref(v___x_594_);
v___x_598_ = lean_unbox_float(v___x_595_);
lean_dec_ref(v___x_595_);
v___x_599_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpW___at___00run_spec__4(v___x_596_, v___x_597_, v___x_598_);
return v___x_599_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__6___boxed(lean_object* v_fst_600_, lean_object* v_fst_601_, lean_object* v_fst_602_, lean_object* v_i_603_){
_start:
{
double v_res_604_; lean_object* v_r_605_; 
v_res_604_ = lp_TensorEngine_run___lam__6(v_fst_600_, v_fst_601_, v_fst_602_, v_i_603_);
v_r_605_ = lean_box_float(v_res_604_);
return v_r_605_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__7(lean_object* v_fst_606_, lean_object* v_fst_607_, lean_object* v_i_608_){
_start:
{
lean_object* v___x_609_; lean_object* v___x_610_; double v___x_611_; double v___x_612_; double v___x_613_; 
lean_inc(v_i_608_);
v___x_609_ = lean_apply_1(v_fst_606_, v_i_608_);
v___x_610_ = lean_apply_1(v_fst_607_, v_i_608_);
v___x_611_ = lean_unbox_float(v___x_609_);
lean_dec_ref(v___x_609_);
v___x_612_ = lean_unbox_float(v___x_610_);
lean_dec_ref(v___x_610_);
v___x_613_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpA___at___00run_spec__6(v___x_611_, v___x_612_);
return v___x_613_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__7___boxed(lean_object* v_fst_614_, lean_object* v_fst_615_, lean_object* v_i_616_){
_start:
{
double v_res_617_; lean_object* v_r_618_; 
v_res_617_ = lp_TensorEngine_run___lam__7(v_fst_614_, v_fst_615_, v_i_616_);
v_r_618_ = lean_box_float(v_res_617_);
return v_r_618_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__8(lean_object* v_fst_619_, lean_object* v_fst_620_, lean_object* v_i_621_){
_start:
{
lean_object* v___x_622_; lean_object* v___x_623_; double v___x_624_; double v___x_625_; double v___x_626_; 
lean_inc(v_i_621_);
v___x_622_ = lean_apply_1(v_fst_619_, v_i_621_);
v___x_623_ = lean_apply_1(v_fst_620_, v_i_621_);
v___x_624_ = lean_unbox_float(v___x_622_);
lean_dec_ref(v___x_622_);
v___x_625_ = lean_unbox_float(v___x_623_);
lean_dec_ref(v___x_623_);
v___x_626_ = lean_float_mul(v___x_624_, v___x_625_);
return v___x_626_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__8___boxed(lean_object* v_fst_627_, lean_object* v_fst_628_, lean_object* v_i_629_){
_start:
{
double v_res_630_; lean_object* v_r_631_; 
v_res_630_ = lp_TensorEngine_run___lam__8(v_fst_627_, v_fst_628_, v_i_629_);
v_r_631_ = lean_box_float(v_res_630_);
return v_r_631_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__9(lean_object* v_fst_632_, lean_object* v_fst_633_, lean_object* v_fst_634_, lean_object* v_i_635_){
_start:
{
lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; double v___x_639_; double v___x_640_; double v___x_641_; double v___x_642_; 
lean_inc_n(v_i_635_, 2);
v___x_636_ = lean_apply_1(v_fst_632_, v_i_635_);
v___x_637_ = lean_apply_1(v_fst_633_, v_i_635_);
v___x_638_ = lean_apply_1(v_fst_634_, v_i_635_);
v___x_639_ = lean_unbox_float(v___x_636_);
lean_dec_ref(v___x_636_);
v___x_640_ = lean_unbox_float(v___x_637_);
lean_dec_ref(v___x_637_);
v___x_641_ = lean_unbox_float(v___x_638_);
lean_dec_ref(v___x_638_);
v___x_642_ = lp_TensorEngine_TensorEngine_Ops_lerpMix___at___00run_spec__7(v___x_639_, v___x_640_, v___x_641_);
return v___x_642_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__9___boxed(lean_object* v_fst_643_, lean_object* v_fst_644_, lean_object* v_fst_645_, lean_object* v_i_646_){
_start:
{
double v_res_647_; lean_object* v_r_648_; 
v_res_647_ = lp_TensorEngine_run___lam__9(v_fst_643_, v_fst_644_, v_fst_645_, v_i_646_);
v_r_648_ = lean_box_float(v_res_647_);
return v_r_648_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0(lean_object* v_w_649_, lean_object* v_x_650_, lean_object* v_j_651_){
_start:
{
lean_object* v___x_652_; lean_object* v___x_653_; double v___x_654_; double v___x_655_; double v___x_656_; 
lean_inc(v_j_651_);
v___x_652_ = lean_apply_1(v_w_649_, v_j_651_);
v___x_653_ = lean_apply_1(v_x_650_, v_j_651_);
v___x_654_ = lean_unbox_float(v___x_652_);
lean_dec_ref(v___x_652_);
v___x_655_ = lean_unbox_float(v___x_653_);
lean_dec_ref(v___x_653_);
v___x_656_ = lean_float_mul(v___x_654_, v___x_655_);
return v___x_656_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0___boxed(lean_object* v_w_657_, lean_object* v_x_658_, lean_object* v_j_659_){
_start:
{
double v_res_660_; lean_object* v_r_661_; 
v_res_660_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0(v_w_657_, v_x_658_, v_j_659_);
v_r_661_ = lean_box_float(v_res_660_);
return v_r_661_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19(lean_object* v_n_662_, lean_object* v_w_663_, lean_object* v_x_664_){
_start:
{
lean_object* v___f_665_; double v___x_666_; 
v___f_665_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___lam__0___boxed), 3, 2);
lean_closure_set(v___f_665_, 0, v_w_663_);
lean_closure_set(v___f_665_, 1, v_x_664_);
v___x_666_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_n_662_, v___f_665_);
return v___x_666_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19___boxed(lean_object* v_n_667_, lean_object* v_w_668_, lean_object* v_x_669_){
_start:
{
double v_res_670_; lean_object* v_r_671_; 
v_res_670_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19(v_n_667_, v_w_668_, v_x_669_);
v_r_671_ = lean_box_float(v_res_670_);
return v_r_671_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0(lean_object* v_x_672_, lean_object* v_j_673_){
_start:
{
lean_object* v___x_674_; double v___x_675_; double v___x_676_; double v___x_677_; 
v___x_674_ = lean_apply_1(v_x_672_, v_j_673_);
v___x_675_ = lean_unbox_float(v___x_674_);
v___x_676_ = lean_unbox_float(v___x_674_);
lean_dec_ref(v___x_674_);
v___x_677_ = lean_float_mul(v___x_675_, v___x_676_);
return v___x_677_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0___boxed(lean_object* v_x_678_, lean_object* v_j_679_){
_start:
{
double v_res_680_; lean_object* v_r_681_; 
v_res_680_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0(v_x_678_, v_j_679_);
v_r_681_ = lean_box_float(v_res_680_);
return v_r_681_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18(lean_object* v_n_682_, lean_object* v_x_683_){
_start:
{
lean_object* v___f_684_; double v___x_685_; double v___x_686_; double v___x_687_; 
v___f_684_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___lam__0___boxed), 2, 1);
lean_closure_set(v___f_684_, 0, v_x_683_);
lean_inc(v_n_682_);
v___x_685_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_gainVjpW___at___00run_spec__0_spec__0(v_n_682_, v___f_684_);
v___x_686_ = lean_float_of_nat(v_n_682_);
v___x_687_ = lean_float_div(v___x_685_, v___x_686_);
return v___x_687_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18___boxed(lean_object* v_n_688_, lean_object* v_x_689_){
_start:
{
double v_res_690_; lean_object* v_r_691_; 
v_res_690_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18(v_n_688_, v_x_689_);
v_r_691_ = lean_box_float(v_res_690_);
return v_r_691_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(lean_object* v_n_692_, double v_eps_693_, lean_object* v_u_694_, lean_object* v_x_695_, lean_object* v_i_696_){
_start:
{
double v___x_697_; double v___x_698_; double v_r_699_; lean_object* v___x_700_; double v___x_701_; double v___x_702_; double v___x_703_; double v___x_704_; lean_object* v___x_705_; double v___x_706_; double v___x_707_; double v___x_708_; double v___x_709_; double v___x_710_; double v___x_711_; double v___x_712_; double v___x_713_; double v___x_714_; 
lean_inc_ref_n(v_x_695_, 2);
lean_inc_n(v_n_692_, 2);
v___x_697_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18(v_n_692_, v_x_695_);
v___x_698_ = lean_float_add(v___x_697_, v_eps_693_);
v_r_699_ = sqrt(v___x_698_);
lean_inc_ref(v_u_694_);
lean_inc(v_i_696_);
v___x_700_ = lean_apply_1(v_u_694_, v_i_696_);
v___x_701_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_702_ = lean_float_div(v___x_701_, v_r_699_);
v___x_703_ = lean_unbox_float(v___x_700_);
lean_dec_ref(v___x_700_);
v___x_704_ = lean_float_mul(v___x_703_, v___x_702_);
v___x_705_ = lean_apply_1(v_x_695_, v_i_696_);
v___x_706_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__19(v_n_692_, v_u_694_, v_x_695_);
v___x_707_ = lean_float_of_nat(v_n_692_);
v___x_708_ = lean_float_mul(v_r_699_, v_r_699_);
v___x_709_ = lean_float_mul(v___x_708_, v_r_699_);
v___x_710_ = lean_float_mul(v___x_707_, v___x_709_);
v___x_711_ = lean_float_div(v___x_706_, v___x_710_);
v___x_712_ = lean_unbox_float(v___x_705_);
lean_dec_ref(v___x_705_);
v___x_713_ = lean_float_mul(v___x_712_, v___x_711_);
v___x_714_ = lean_float_sub(v___x_704_, v___x_713_);
return v___x_714_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10___boxed(lean_object* v_n_715_, lean_object* v_eps_716_, lean_object* v_u_717_, lean_object* v_x_718_, lean_object* v_i_719_){
_start:
{
double v_eps_boxed_720_; double v_res_721_; lean_object* v_r_722_; 
v_eps_boxed_720_ = lean_unbox_float(v_eps_716_);
lean_dec_ref(v_eps_716_);
v_res_721_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(v_n_715_, v_eps_boxed_720_, v_u_717_, v_x_718_, v_i_719_);
v_r_722_ = lean_box_float(v_res_721_);
return v_r_722_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(double v_factor_723_, lean_object* v_step_724_, lean_object* v_x_725_, lean_object* v_branch_726_, lean_object* v_i_727_){
_start:
{
lean_object* v___x_728_; lean_object* v___x_729_; double v___x_730_; double v___x_731_; lean_object* v___x_732_; double v___x_733_; double v___x_734_; double v___x_735_; double v___x_736_; double v___x_737_; double v___x_738_; 
lean_inc_n(v_i_727_, 2);
v___x_728_ = lean_apply_1(v_x_725_, v_i_727_);
v___x_729_ = lean_apply_1(v_step_724_, v_i_727_);
v___x_730_ = lean_unbox_float(v___x_729_);
lean_dec_ref(v___x_729_);
v___x_731_ = lean_float_mul(v_factor_723_, v___x_730_);
v___x_732_ = lean_apply_1(v_branch_726_, v_i_727_);
v___x_733_ = lean_unbox_float(v___x_732_);
lean_dec_ref(v___x_732_);
v___x_734_ = lean_unbox_float(v___x_728_);
v___x_735_ = lean_float_sub(v___x_733_, v___x_734_);
v___x_736_ = lean_float_mul(v___x_731_, v___x_735_);
v___x_737_ = lean_unbox_float(v___x_728_);
lean_dec_ref(v___x_728_);
v___x_738_ = lean_float_add(v___x_737_, v___x_736_);
return v___x_738_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg___boxed(lean_object* v_factor_739_, lean_object* v_step_740_, lean_object* v_x_741_, lean_object* v_branch_742_, lean_object* v_i_743_){
_start:
{
double v_factor_boxed_744_; double v_res_745_; lean_object* v_r_746_; 
v_factor_boxed_744_ = lean_unbox_float(v_factor_739_);
lean_dec_ref(v_factor_739_);
v_res_745_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(v_factor_boxed_744_, v_step_740_, v_x_741_, v_branch_742_, v_i_743_);
v_r_746_ = lean_box_float(v_res_745_);
return v_r_746_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0(double v_factor_747_, lean_object* v_step_748_, lean_object* v_x_749_, lean_object* v_br_750_, lean_object* v___y_751_){
_start:
{
double v___x_752_; 
v___x_752_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(v_factor_747_, v_step_748_, v_x_749_, v_br_750_, v___y_751_);
return v___x_752_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0___boxed(lean_object* v_factor_753_, lean_object* v_step_754_, lean_object* v_x_755_, lean_object* v_br_756_, lean_object* v___y_757_){
_start:
{
double v_factor_boxed_758_; double v_res_759_; lean_object* v_r_760_; 
v_factor_boxed_758_ = lean_unbox_float(v_factor_753_);
lean_dec_ref(v_factor_753_);
v_res_759_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0(v_factor_boxed_758_, v_step_754_, v_x_755_, v_br_756_, v___y_757_);
v_r_760_ = lean_box_float(v_res_759_);
return v_r_760_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10(lean_object* v_n_761_, double v_eps_762_, double v_factor_763_, lean_object* v_step_764_, lean_object* v_x_765_, lean_object* v_br_766_, lean_object* v_dy_767_, lean_object* v_i_768_){
_start:
{
lean_object* v___x_769_; lean_object* v___f_770_; double v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; double v___x_774_; double v___x_775_; double v___x_776_; double v___x_777_; double v___x_778_; 
v___x_769_ = lean_box_float(v_factor_763_);
lean_inc_ref(v_br_766_);
lean_inc_ref(v_x_765_);
v___f_770_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0___boxed), 5, 4);
lean_closure_set(v___f_770_, 0, v___x_769_);
lean_closure_set(v___f_770_, 1, v_step_764_);
lean_closure_set(v___f_770_, 2, v_x_765_);
lean_closure_set(v___f_770_, 3, v_br_766_);
lean_inc_n(v_i_768_, 2);
v___x_771_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(v_n_761_, v_eps_762_, v_dy_767_, v___f_770_, v_i_768_);
v___x_772_ = lean_apply_1(v_br_766_, v_i_768_);
v___x_773_ = lean_apply_1(v_x_765_, v_i_768_);
v___x_774_ = lean_unbox_float(v___x_772_);
lean_dec_ref(v___x_772_);
v___x_775_ = lean_unbox_float(v___x_773_);
lean_dec_ref(v___x_773_);
v___x_776_ = lean_float_sub(v___x_774_, v___x_775_);
v___x_777_ = lean_float_mul(v_factor_763_, v___x_776_);
v___x_778_ = lean_float_mul(v___x_771_, v___x_777_);
return v___x_778_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10___boxed(lean_object* v_n_779_, lean_object* v_eps_780_, lean_object* v_factor_781_, lean_object* v_step_782_, lean_object* v_x_783_, lean_object* v_br_784_, lean_object* v_dy_785_, lean_object* v_i_786_){
_start:
{
double v_eps_boxed_787_; double v_factor_boxed_788_; double v_res_789_; lean_object* v_r_790_; 
v_eps_boxed_787_ = lean_unbox_float(v_eps_780_);
lean_dec_ref(v_eps_780_);
v_factor_boxed_788_ = lean_unbox_float(v_factor_781_);
lean_dec_ref(v_factor_781_);
v_res_789_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10(v_n_779_, v_eps_boxed_787_, v_factor_boxed_788_, v_step_782_, v_x_783_, v_br_784_, v_dy_785_, v_i_786_);
v_r_790_ = lean_box_float(v_res_789_);
return v_r_790_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__10(lean_object* v_fst_791_, double v_fst_792_, double v_fst_793_, lean_object* v_fst_794_, lean_object* v_fst_795_, lean_object* v_fst_796_, lean_object* v_fst_797_, lean_object* v___y_798_){
_start:
{
double v___x_799_; 
v___x_799_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___at___00run_spec__10(v_fst_791_, v_fst_792_, v_fst_793_, v_fst_794_, v_fst_795_, v_fst_796_, v_fst_797_, v___y_798_);
return v___x_799_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__10___boxed(lean_object* v_fst_800_, lean_object* v_fst_801_, lean_object* v_fst_802_, lean_object* v_fst_803_, lean_object* v_fst_804_, lean_object* v_fst_805_, lean_object* v_fst_806_, lean_object* v___y_807_){
_start:
{
double v_fst_17959__boxed_808_; double v_fst_17960__boxed_809_; double v_res_810_; lean_object* v_r_811_; 
v_fst_17959__boxed_808_ = lean_unbox_float(v_fst_801_);
lean_dec_ref(v_fst_801_);
v_fst_17960__boxed_809_ = lean_unbox_float(v_fst_802_);
lean_dec_ref(v_fst_802_);
v_res_810_ = lp_TensorEngine_run___lam__10(v_fst_800_, v_fst_17959__boxed_808_, v_fst_17960__boxed_809_, v_fst_803_, v_fst_804_, v_fst_805_, v_fst_806_, v___y_807_);
v_r_811_ = lean_box_float(v_res_810_);
return v_r_811_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9(lean_object* v_n_812_, double v_eps_813_, double v_factor_814_, lean_object* v_step_815_, lean_object* v_x_816_, lean_object* v_br_817_, lean_object* v_dy_818_, lean_object* v_i_819_){
_start:
{
lean_object* v___x_820_; lean_object* v___f_821_; double v___x_822_; lean_object* v___x_823_; double v___x_824_; double v___x_825_; double v___x_826_; 
v___x_820_ = lean_box_float(v_factor_814_);
lean_inc_ref(v_step_815_);
v___f_821_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0___boxed), 5, 4);
lean_closure_set(v___f_821_, 0, v___x_820_);
lean_closure_set(v___f_821_, 1, v_step_815_);
lean_closure_set(v___f_821_, 2, v_x_816_);
lean_closure_set(v___f_821_, 3, v_br_817_);
lean_inc(v_i_819_);
v___x_822_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(v_n_812_, v_eps_813_, v_dy_818_, v___f_821_, v_i_819_);
v___x_823_ = lean_apply_1(v_step_815_, v_i_819_);
v___x_824_ = lean_unbox_float(v___x_823_);
lean_dec_ref(v___x_823_);
v___x_825_ = lean_float_mul(v_factor_814_, v___x_824_);
v___x_826_ = lean_float_mul(v___x_822_, v___x_825_);
return v___x_826_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9___boxed(lean_object* v_n_827_, lean_object* v_eps_828_, lean_object* v_factor_829_, lean_object* v_step_830_, lean_object* v_x_831_, lean_object* v_br_832_, lean_object* v_dy_833_, lean_object* v_i_834_){
_start:
{
double v_eps_boxed_835_; double v_factor_boxed_836_; double v_res_837_; lean_object* v_r_838_; 
v_eps_boxed_835_ = lean_unbox_float(v_eps_828_);
lean_dec_ref(v_eps_828_);
v_factor_boxed_836_ = lean_unbox_float(v_factor_829_);
lean_dec_ref(v_factor_829_);
v_res_837_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9(v_n_827_, v_eps_boxed_835_, v_factor_boxed_836_, v_step_830_, v_x_831_, v_br_832_, v_dy_833_, v_i_834_);
v_r_838_ = lean_box_float(v_res_837_);
return v_r_838_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__11(lean_object* v_fst_839_, double v_fst_840_, double v_fst_841_, lean_object* v_fst_842_, lean_object* v_fst_843_, lean_object* v_fst_844_, lean_object* v_fst_845_, lean_object* v___y_846_){
_start:
{
double v___x_847_; 
v___x_847_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___at___00run_spec__9(v_fst_839_, v_fst_840_, v_fst_841_, v_fst_842_, v_fst_843_, v_fst_844_, v_fst_845_, v___y_846_);
return v___x_847_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__11___boxed(lean_object* v_fst_848_, lean_object* v_fst_849_, lean_object* v_fst_850_, lean_object* v_fst_851_, lean_object* v_fst_852_, lean_object* v_fst_853_, lean_object* v_fst_854_, lean_object* v___y_855_){
_start:
{
double v_fst_17999__boxed_856_; double v_fst_18000__boxed_857_; double v_res_858_; lean_object* v_r_859_; 
v_fst_17999__boxed_856_ = lean_unbox_float(v_fst_849_);
lean_dec_ref(v_fst_849_);
v_fst_18000__boxed_857_ = lean_unbox_float(v_fst_850_);
lean_dec_ref(v_fst_850_);
v_res_858_ = lp_TensorEngine_run___lam__11(v_fst_848_, v_fst_17999__boxed_856_, v_fst_18000__boxed_857_, v_fst_851_, v_fst_852_, v_fst_853_, v_fst_854_, v___y_855_);
v_r_859_ = lean_box_float(v_res_858_);
return v_r_859_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8(lean_object* v_n_860_, double v_eps_861_, double v_factor_862_, lean_object* v_step_863_, lean_object* v_x_864_, lean_object* v_br_865_, lean_object* v_dy_866_, lean_object* v_i_867_){
_start:
{
lean_object* v___x_868_; lean_object* v___f_869_; double v___x_870_; double v___x_871_; lean_object* v___x_872_; double v___x_873_; double v___x_874_; double v___x_875_; double v___x_876_; 
v___x_868_ = lean_box_float(v_factor_862_);
lean_inc_ref(v_step_863_);
v___f_869_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___lam__0___boxed), 5, 4);
lean_closure_set(v___f_869_, 0, v___x_868_);
lean_closure_set(v___f_869_, 1, v_step_863_);
lean_closure_set(v___f_869_, 2, v_x_864_);
lean_closure_set(v___f_869_, 3, v_br_865_);
lean_inc(v_i_867_);
v___x_870_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10(v_n_860_, v_eps_861_, v_dy_866_, v___f_869_, v_i_867_);
v___x_871_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_872_ = lean_apply_1(v_step_863_, v_i_867_);
v___x_873_ = lean_unbox_float(v___x_872_);
lean_dec_ref(v___x_872_);
v___x_874_ = lean_float_mul(v_factor_862_, v___x_873_);
v___x_875_ = lean_float_sub(v___x_871_, v___x_874_);
v___x_876_ = lean_float_mul(v___x_870_, v___x_875_);
return v___x_876_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8___boxed(lean_object* v_n_877_, lean_object* v_eps_878_, lean_object* v_factor_879_, lean_object* v_step_880_, lean_object* v_x_881_, lean_object* v_br_882_, lean_object* v_dy_883_, lean_object* v_i_884_){
_start:
{
double v_eps_boxed_885_; double v_factor_boxed_886_; double v_res_887_; lean_object* v_r_888_; 
v_eps_boxed_885_ = lean_unbox_float(v_eps_878_);
lean_dec_ref(v_eps_878_);
v_factor_boxed_886_ = lean_unbox_float(v_factor_879_);
lean_dec_ref(v_factor_879_);
v_res_887_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8(v_n_877_, v_eps_boxed_885_, v_factor_boxed_886_, v_step_880_, v_x_881_, v_br_882_, v_dy_883_, v_i_884_);
v_r_888_ = lean_box_float(v_res_887_);
return v_r_888_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__12(lean_object* v_fst_889_, double v_fst_890_, double v_fst_891_, lean_object* v_fst_892_, lean_object* v_fst_893_, lean_object* v_fst_894_, lean_object* v_fst_895_, lean_object* v___y_896_){
_start:
{
double v___x_897_; 
v___x_897_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___at___00run_spec__8(v_fst_889_, v_fst_890_, v_fst_891_, v_fst_892_, v_fst_893_, v_fst_894_, v_fst_895_, v___y_896_);
return v___x_897_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__12___boxed(lean_object* v_fst_898_, lean_object* v_fst_899_, lean_object* v_fst_900_, lean_object* v_fst_901_, lean_object* v_fst_902_, lean_object* v_fst_903_, lean_object* v_fst_904_, lean_object* v___y_905_){
_start:
{
double v_fst_18046__boxed_906_; double v_fst_18047__boxed_907_; double v_res_908_; lean_object* v_r_909_; 
v_fst_18046__boxed_906_ = lean_unbox_float(v_fst_899_);
lean_dec_ref(v_fst_899_);
v_fst_18047__boxed_907_ = lean_unbox_float(v_fst_900_);
lean_dec_ref(v_fst_900_);
v_res_908_ = lp_TensorEngine_run___lam__12(v_fst_898_, v_fst_18046__boxed_906_, v_fst_18047__boxed_907_, v_fst_901_, v_fst_902_, v_fst_903_, v_fst_904_, v___y_905_);
v_r_909_ = lean_box_float(v_res_908_);
return v_r_909_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0(double v_factor_910_, lean_object* v_step_911_, lean_object* v_x_912_, lean_object* v_branch_913_, lean_object* v___y_914_){
_start:
{
double v___x_915_; 
v___x_915_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(v_factor_910_, v_step_911_, v_x_912_, v_branch_913_, v___y_914_);
return v___x_915_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0___boxed(lean_object* v_factor_916_, lean_object* v_step_917_, lean_object* v_x_918_, lean_object* v_branch_919_, lean_object* v___y_920_){
_start:
{
double v_factor_boxed_921_; double v_res_922_; lean_object* v_r_923_; 
v_factor_boxed_921_ = lean_unbox_float(v_factor_916_);
lean_dec_ref(v_factor_916_);
v_res_922_ = lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0(v_factor_boxed_921_, v_step_917_, v_x_918_, v_branch_919_, v___y_920_);
v_r_923_ = lean_box_float(v_res_922_);
return v_r_923_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14(lean_object* v_n_924_, double v_eps_925_, lean_object* v_x_926_, lean_object* v_i_927_){
_start:
{
lean_object* v___x_928_; double v___x_929_; double v___x_930_; double v___x_931_; double v___x_932_; double v___x_933_; double v___x_934_; double v___x_935_; 
lean_inc_ref(v_x_926_);
v___x_928_ = lean_apply_1(v_x_926_, v_i_927_);
v___x_929_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_hardSigmoid___at___00activation_spec__0___closed__1);
v___x_930_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnormVjp___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__10_spec__18(v_n_924_, v_x_926_);
v___x_931_ = lean_float_add(v___x_930_, v_eps_925_);
v___x_932_ = sqrt(v___x_931_);
v___x_933_ = lean_float_div(v___x_929_, v___x_932_);
v___x_934_ = lean_unbox_float(v___x_928_);
lean_dec_ref(v___x_928_);
v___x_935_ = lean_float_mul(v___x_934_, v___x_933_);
return v___x_935_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14___boxed(lean_object* v_n_936_, lean_object* v_eps_937_, lean_object* v_x_938_, lean_object* v_i_939_){
_start:
{
double v_eps_boxed_940_; double v_res_941_; lean_object* v_r_942_; 
v_eps_boxed_940_ = lean_unbox_float(v_eps_937_);
lean_dec_ref(v_eps_937_);
v_res_941_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14(v_n_936_, v_eps_boxed_940_, v_x_938_, v_i_939_);
v_r_942_ = lean_box_float(v_res_941_);
return v_r_942_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11(lean_object* v_n_943_, double v_eps_944_, double v_factor_945_, lean_object* v_step_946_, lean_object* v_x_947_, lean_object* v_branch_948_, lean_object* v_a_949_){
_start:
{
lean_object* v___x_950_; lean_object* v___f_951_; double v___x_952_; 
v___x_950_ = lean_box_float(v_factor_945_);
v___f_951_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___lam__0___boxed), 5, 4);
lean_closure_set(v___f_951_, 0, v___x_950_);
lean_closure_set(v___f_951_, 1, v_step_946_);
lean_closure_set(v___f_951_, 2, v_x_947_);
lean_closure_set(v___f_951_, 3, v_branch_948_);
v___x_952_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00TensorEngine_Ops_normResidual___at___00run_spec__11_spec__14(v_n_943_, v_eps_944_, v___f_951_, v_a_949_);
return v___x_952_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11___boxed(lean_object* v_n_953_, lean_object* v_eps_954_, lean_object* v_factor_955_, lean_object* v_step_956_, lean_object* v_x_957_, lean_object* v_branch_958_, lean_object* v_a_959_){
_start:
{
double v_eps_boxed_960_; double v_factor_boxed_961_; double v_res_962_; lean_object* v_r_963_; 
v_eps_boxed_960_ = lean_unbox_float(v_eps_954_);
lean_dec_ref(v_eps_954_);
v_factor_boxed_961_ = lean_unbox_float(v_factor_955_);
lean_dec_ref(v_factor_955_);
v_res_962_ = lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11(v_n_953_, v_eps_boxed_960_, v_factor_boxed_961_, v_step_956_, v_x_957_, v_branch_958_, v_a_959_);
v_r_963_ = lean_box_float(v_res_962_);
return v_r_963_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__13(lean_object* v_fst_964_, double v_fst_965_, double v_fst_966_, lean_object* v_fst_967_, lean_object* v_fst_968_, lean_object* v_fst_969_, lean_object* v___y_970_){
_start:
{
double v___x_971_; 
v___x_971_ = lp_TensorEngine_TensorEngine_Ops_normResidual___at___00run_spec__11(v_fst_964_, v_fst_965_, v_fst_966_, v_fst_967_, v_fst_968_, v_fst_969_, v___y_970_);
return v___x_971_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__13___boxed(lean_object* v_fst_972_, lean_object* v_fst_973_, lean_object* v_fst_974_, lean_object* v_fst_975_, lean_object* v_fst_976_, lean_object* v_fst_977_, lean_object* v___y_978_){
_start:
{
double v_fst_18105__boxed_979_; double v_fst_18106__boxed_980_; double v_res_981_; lean_object* v_r_982_; 
v_fst_18105__boxed_979_ = lean_unbox_float(v_fst_973_);
lean_dec_ref(v_fst_973_);
v_fst_18106__boxed_980_ = lean_unbox_float(v_fst_974_);
lean_dec_ref(v_fst_974_);
v_res_981_ = lp_TensorEngine_run___lam__13(v_fst_972_, v_fst_18105__boxed_979_, v_fst_18106__boxed_980_, v_fst_975_, v_fst_976_, v_fst_977_, v___y_978_);
v_r_982_ = lean_box_float(v_res_981_);
return v_r_982_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__14(lean_object* v_fst_983_, lean_object* v_fst_984_, double v_fst_985_, lean_object* v_i_986_){
_start:
{
lean_object* v___x_987_; lean_object* v___x_988_; double v___x_989_; double v___x_990_; double v___x_991_; 
lean_inc(v_i_986_);
v___x_987_ = lean_apply_1(v_fst_983_, v_i_986_);
v___x_988_ = lean_apply_1(v_fst_984_, v_i_986_);
v___x_989_ = lean_unbox_float(v___x_987_);
lean_dec_ref(v___x_987_);
v___x_990_ = lean_unbox_float(v___x_988_);
lean_dec_ref(v___x_988_);
v___x_991_ = lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13(v___x_989_, v___x_990_, v_fst_985_);
return v___x_991_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__14___boxed(lean_object* v_fst_992_, lean_object* v_fst_993_, lean_object* v_fst_994_, lean_object* v_i_995_){
_start:
{
double v_fst_18129__boxed_996_; double v_res_997_; lean_object* v_r_998_; 
v_fst_18129__boxed_996_ = lean_unbox_float(v_fst_994_);
lean_dec_ref(v_fst_994_);
v_res_997_ = lp_TensorEngine_run___lam__14(v_fst_992_, v_fst_993_, v_fst_18129__boxed_996_, v_i_995_);
v_r_998_ = lean_box_float(v_res_997_);
return v_r_998_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__15(lean_object* v_fst_999_, double v_fst_1000_, lean_object* v_i_1001_){
_start:
{
lean_object* v___x_1002_; double v___x_1003_; double v___x_1004_; 
v___x_1002_ = lean_apply_1(v_fst_999_, v_i_1001_);
v___x_1003_ = lean_unbox_float(v___x_1002_);
lean_dec_ref(v___x_1002_);
v___x_1004_ = lean_float_add(v___x_1003_, v_fst_1000_);
return v___x_1004_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__15___boxed(lean_object* v_fst_1005_, lean_object* v_fst_1006_, lean_object* v_i_1007_){
_start:
{
double v_fst_18147__boxed_1008_; double v_res_1009_; lean_object* v_r_1010_; 
v_fst_18147__boxed_1008_ = lean_unbox_float(v_fst_1006_);
lean_dec_ref(v_fst_1006_);
v_res_1009_ = lp_TensorEngine_run___lam__15(v_fst_1005_, v_fst_18147__boxed_1008_, v_i_1007_);
v_r_1010_ = lean_box_float(v_res_1009_);
return v_r_1010_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__17(lean_object* v_fst_1011_, double v_fst_1012_, lean_object* v_i_1013_){
_start:
{
lean_object* v___x_1014_; double v___x_1015_; double v___x_1016_; 
v___x_1014_ = lean_apply_1(v_fst_1011_, v_i_1013_);
v___x_1015_ = lean_unbox_float(v___x_1014_);
lean_dec_ref(v___x_1014_);
v___x_1016_ = lean_float_mul(v___x_1015_, v_fst_1012_);
return v___x_1016_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__17___boxed(lean_object* v_fst_1017_, lean_object* v_fst_1018_, lean_object* v_i_1019_){
_start:
{
double v_fst_18159__boxed_1020_; double v_res_1021_; lean_object* v_r_1022_; 
v_fst_18159__boxed_1020_ = lean_unbox_float(v_fst_1018_);
lean_dec_ref(v_fst_1018_);
v_res_1021_ = lp_TensorEngine_run___lam__17(v_fst_1017_, v_fst_18159__boxed_1020_, v_i_1019_);
v_r_1022_ = lean_box_float(v_res_1021_);
return v_r_1022_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__18(lean_object* v_fst_1023_, lean_object* v_fst_1024_, lean_object* v_i_1025_){
_start:
{
lean_object* v___x_1026_; lean_object* v___x_1027_; double v___x_1028_; double v___x_1029_; double v___x_1030_; 
lean_inc(v_i_1025_);
v___x_1026_ = lean_apply_1(v_fst_1023_, v_i_1025_);
v___x_1027_ = lean_apply_1(v_fst_1024_, v_i_1025_);
v___x_1028_ = lean_unbox_float(v___x_1026_);
lean_dec_ref(v___x_1026_);
v___x_1029_ = lean_unbox_float(v___x_1027_);
lean_dec_ref(v___x_1027_);
v___x_1030_ = lean_float_add(v___x_1028_, v___x_1029_);
return v___x_1030_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__18___boxed(lean_object* v_fst_1031_, lean_object* v_fst_1032_, lean_object* v_i_1033_){
_start:
{
double v_res_1034_; lean_object* v_r_1035_; 
v_res_1034_ = lp_TensorEngine_run___lam__18(v_fst_1031_, v_fst_1032_, v_i_1033_);
v_r_1035_ = lean_box_float(v_res_1034_);
return v_r_1035_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__19(lean_object* v_fst_1036_, lean_object* v_fst_1037_, lean_object* v_fst_1038_, lean_object* v_x_1039_, lean_object* v_x_1040_, lean_object* v___y_1041_){
_start:
{
if (lean_obj_tag(v_x_1039_) == 0)
{
lean_object* v___x_1042_; lean_object* v___x_1043_; lean_object* v___x_1044_; 
lean_dec_ref(v_fst_1037_);
lean_dec_ref(v_fst_1036_);
v___x_1042_ = l_List_reverse___redArg(v_x_1040_);
v___x_1043_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1043_, 0, v___x_1042_);
lean_ctor_set(v___x_1043_, 1, v___y_1041_);
v___x_1044_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1044_, 0, v___x_1043_);
return v___x_1044_;
}
else
{
lean_object* v_head_1045_; lean_object* v_tail_1046_; lean_object* v___x_1048_; uint8_t v_isShared_1049_; uint8_t v_isSharedCheck_1068_; 
v_head_1045_ = lean_ctor_get(v_x_1039_, 0);
v_tail_1046_ = lean_ctor_get(v_x_1039_, 1);
v_isSharedCheck_1068_ = !lean_is_exclusive(v_x_1039_);
if (v_isSharedCheck_1068_ == 0)
{
v___x_1048_ = v_x_1039_;
v_isShared_1049_ = v_isSharedCheck_1068_;
goto v_resetjp_1047_;
}
else
{
lean_inc(v_tail_1046_);
lean_inc(v_head_1045_);
lean_dec(v_x_1039_);
v___x_1048_ = lean_box(0);
v_isShared_1049_ = v_isSharedCheck_1068_;
goto v_resetjp_1047_;
}
v_resetjp_1047_:
{
lean_object* v___x_1050_; lean_object* v___x_1051_; double v___x_1052_; double v___x_1053_; lean_object* v___x_1054_; 
lean_inc_ref(v_fst_1036_);
lean_inc(v_head_1045_);
v___x_1050_ = lean_apply_1(v_fst_1036_, v_head_1045_);
lean_inc_ref(v_fst_1037_);
v___x_1051_ = lean_apply_1(v_fst_1037_, v_head_1045_);
v___x_1052_ = lean_unbox_float(v___x_1050_);
lean_dec_ref(v___x_1050_);
v___x_1053_ = lean_unbox_float(v___x_1051_);
lean_dec_ref(v___x_1051_);
v___x_1054_ = lp_TensorEngine_activationVjp(v_fst_1038_, v___x_1052_, v___x_1053_);
if (lean_obj_tag(v___x_1054_) == 0)
{
lean_object* v_a_1055_; lean_object* v___x_1057_; uint8_t v_isShared_1058_; uint8_t v_isSharedCheck_1062_; 
lean_del_object(v___x_1048_);
lean_dec(v_tail_1046_);
lean_dec(v___y_1041_);
lean_dec(v_x_1040_);
lean_dec_ref(v_fst_1037_);
lean_dec_ref(v_fst_1036_);
v_a_1055_ = lean_ctor_get(v___x_1054_, 0);
v_isSharedCheck_1062_ = !lean_is_exclusive(v___x_1054_);
if (v_isSharedCheck_1062_ == 0)
{
v___x_1057_ = v___x_1054_;
v_isShared_1058_ = v_isSharedCheck_1062_;
goto v_resetjp_1056_;
}
else
{
lean_inc(v_a_1055_);
lean_dec(v___x_1054_);
v___x_1057_ = lean_box(0);
v_isShared_1058_ = v_isSharedCheck_1062_;
goto v_resetjp_1056_;
}
v_resetjp_1056_:
{
lean_object* v___x_1060_; 
if (v_isShared_1058_ == 0)
{
v___x_1060_ = v___x_1057_;
goto v_reusejp_1059_;
}
else
{
lean_object* v_reuseFailAlloc_1061_; 
v_reuseFailAlloc_1061_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1061_, 0, v_a_1055_);
v___x_1060_ = v_reuseFailAlloc_1061_;
goto v_reusejp_1059_;
}
v_reusejp_1059_:
{
return v___x_1060_;
}
}
}
else
{
lean_object* v_a_1063_; lean_object* v___x_1065_; 
v_a_1063_ = lean_ctor_get(v___x_1054_, 0);
lean_inc(v_a_1063_);
lean_dec_ref_known(v___x_1054_, 1);
if (v_isShared_1049_ == 0)
{
lean_ctor_set(v___x_1048_, 1, v_x_1040_);
lean_ctor_set(v___x_1048_, 0, v_a_1063_);
v___x_1065_ = v___x_1048_;
goto v_reusejp_1064_;
}
else
{
lean_object* v_reuseFailAlloc_1067_; 
v_reuseFailAlloc_1067_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1067_, 0, v_a_1063_);
lean_ctor_set(v_reuseFailAlloc_1067_, 1, v_x_1040_);
v___x_1065_ = v_reuseFailAlloc_1067_;
goto v_reusejp_1064_;
}
v_reusejp_1064_:
{
v_x_1039_ = v_tail_1046_;
v_x_1040_ = v___x_1065_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__19___boxed(lean_object* v_fst_1069_, lean_object* v_fst_1070_, lean_object* v_fst_1071_, lean_object* v_x_1072_, lean_object* v_x_1073_, lean_object* v___y_1074_){
_start:
{
lean_object* v_res_1075_; 
v_res_1075_ = lp_TensorEngine_List_mapM_loop___at___00run_spec__19(v_fst_1069_, v_fst_1070_, v_fst_1071_, v_x_1072_, v_x_1073_, v___y_1074_);
lean_dec_ref(v_fst_1071_);
return v_res_1075_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__20(lean_object* v_fst_1076_, lean_object* v_fst_1077_, lean_object* v_x_1078_, lean_object* v_x_1079_, lean_object* v___y_1080_){
_start:
{
if (lean_obj_tag(v_x_1078_) == 0)
{
lean_object* v___x_1081_; lean_object* v___x_1082_; lean_object* v___x_1083_; 
lean_dec_ref(v_fst_1076_);
v___x_1081_ = l_List_reverse___redArg(v_x_1079_);
v___x_1082_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1082_, 0, v___x_1081_);
lean_ctor_set(v___x_1082_, 1, v___y_1080_);
v___x_1083_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1083_, 0, v___x_1082_);
return v___x_1083_;
}
else
{
lean_object* v_head_1084_; lean_object* v_tail_1085_; lean_object* v___x_1087_; uint8_t v_isShared_1088_; uint8_t v_isSharedCheck_1105_; 
v_head_1084_ = lean_ctor_get(v_x_1078_, 0);
v_tail_1085_ = lean_ctor_get(v_x_1078_, 1);
v_isSharedCheck_1105_ = !lean_is_exclusive(v_x_1078_);
if (v_isSharedCheck_1105_ == 0)
{
v___x_1087_ = v_x_1078_;
v_isShared_1088_ = v_isSharedCheck_1105_;
goto v_resetjp_1086_;
}
else
{
lean_inc(v_tail_1085_);
lean_inc(v_head_1084_);
lean_dec(v_x_1078_);
v___x_1087_ = lean_box(0);
v_isShared_1088_ = v_isSharedCheck_1105_;
goto v_resetjp_1086_;
}
v_resetjp_1086_:
{
lean_object* v___x_1089_; double v___x_1090_; lean_object* v___x_1091_; 
lean_inc_ref(v_fst_1076_);
v___x_1089_ = lean_apply_1(v_fst_1076_, v_head_1084_);
v___x_1090_ = lean_unbox_float(v___x_1089_);
lean_dec_ref(v___x_1089_);
v___x_1091_ = lp_TensorEngine_activation(v_fst_1077_, v___x_1090_);
if (lean_obj_tag(v___x_1091_) == 0)
{
lean_object* v_a_1092_; lean_object* v___x_1094_; uint8_t v_isShared_1095_; uint8_t v_isSharedCheck_1099_; 
lean_del_object(v___x_1087_);
lean_dec(v_tail_1085_);
lean_dec(v___y_1080_);
lean_dec(v_x_1079_);
lean_dec_ref(v_fst_1076_);
v_a_1092_ = lean_ctor_get(v___x_1091_, 0);
v_isSharedCheck_1099_ = !lean_is_exclusive(v___x_1091_);
if (v_isSharedCheck_1099_ == 0)
{
v___x_1094_ = v___x_1091_;
v_isShared_1095_ = v_isSharedCheck_1099_;
goto v_resetjp_1093_;
}
else
{
lean_inc(v_a_1092_);
lean_dec(v___x_1091_);
v___x_1094_ = lean_box(0);
v_isShared_1095_ = v_isSharedCheck_1099_;
goto v_resetjp_1093_;
}
v_resetjp_1093_:
{
lean_object* v___x_1097_; 
if (v_isShared_1095_ == 0)
{
v___x_1097_ = v___x_1094_;
goto v_reusejp_1096_;
}
else
{
lean_object* v_reuseFailAlloc_1098_; 
v_reuseFailAlloc_1098_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1098_, 0, v_a_1092_);
v___x_1097_ = v_reuseFailAlloc_1098_;
goto v_reusejp_1096_;
}
v_reusejp_1096_:
{
return v___x_1097_;
}
}
}
else
{
lean_object* v_a_1100_; lean_object* v___x_1102_; 
v_a_1100_ = lean_ctor_get(v___x_1091_, 0);
lean_inc(v_a_1100_);
lean_dec_ref_known(v___x_1091_, 1);
if (v_isShared_1088_ == 0)
{
lean_ctor_set(v___x_1087_, 1, v_x_1079_);
lean_ctor_set(v___x_1087_, 0, v_a_1100_);
v___x_1102_ = v___x_1087_;
goto v_reusejp_1101_;
}
else
{
lean_object* v_reuseFailAlloc_1104_; 
v_reuseFailAlloc_1104_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1104_, 0, v_a_1100_);
lean_ctor_set(v_reuseFailAlloc_1104_, 1, v_x_1079_);
v___x_1102_ = v_reuseFailAlloc_1104_;
goto v_reusejp_1101_;
}
v_reusejp_1101_:
{
v_x_1078_ = v_tail_1085_;
v_x_1079_ = v___x_1102_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00run_spec__20___boxed(lean_object* v_fst_1106_, lean_object* v_fst_1107_, lean_object* v_x_1108_, lean_object* v_x_1109_, lean_object* v___y_1110_){
_start:
{
lean_object* v_res_1111_; 
v_res_1111_ = lp_TensorEngine_List_mapM_loop___at___00run_spec__20(v_fst_1106_, v_fst_1107_, v_x_1108_, v_x_1109_, v___y_1110_);
lean_dec_ref(v_fst_1107_);
return v_res_1111_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16(lean_object* v_b_1112_, double v_factor_1113_, double v_x_1114_, lean_object* v_x_1115_){
_start:
{
if (lean_obj_tag(v_x_1115_) == 0)
{
lean_dec_ref(v_b_1112_);
return v_x_1114_;
}
else
{
lean_object* v_head_1116_; lean_object* v_tail_1117_; lean_object* v___x_1118_; double v___x_1119_; double v___x_1120_; 
v_head_1116_ = lean_ctor_get(v_x_1115_, 0);
lean_inc(v_head_1116_);
v_tail_1117_ = lean_ctor_get(v_x_1115_, 1);
lean_inc(v_tail_1117_);
lean_dec_ref_known(v_x_1115_, 2);
lean_inc_ref(v_b_1112_);
v___x_1118_ = lean_apply_1(v_b_1112_, v_head_1116_);
v___x_1119_ = lean_unbox_float(v___x_1118_);
lean_dec_ref(v___x_1118_);
v___x_1120_ = lp_TensorEngine_TensorEngine_Ops_residualAdd___at___00run_spec__13(v_x_1114_, v___x_1119_, v_factor_1113_);
v_x_1114_ = v___x_1120_;
v_x_1115_ = v_tail_1117_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16___boxed(lean_object* v_b_1122_, lean_object* v_factor_1123_, lean_object* v_x_1124_, lean_object* v_x_1125_){
_start:
{
double v_factor_boxed_1126_; double v_x_18323__boxed_1127_; double v_res_1128_; lean_object* v_r_1129_; 
v_factor_boxed_1126_ = lean_unbox_float(v_factor_1123_);
lean_dec_ref(v_factor_1123_);
v_x_18323__boxed_1127_ = lean_unbox_float(v_x_1124_);
lean_dec_ref(v_x_1124_);
v_res_1128_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16(v_b_1122_, v_factor_boxed_1126_, v_x_18323__boxed_1127_, v_x_1125_);
v_r_1129_ = lean_box_float(v_res_1128_);
return v_r_1129_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12(lean_object* v_L_1130_, double v_factor_1131_, double v_x0_1132_, lean_object* v_b_1133_){
_start:
{
lean_object* v___x_1134_; double v___x_1135_; 
v___x_1134_ = l_List_finRange(v_L_1130_);
v___x_1135_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_residualStack___at___00run_spec__12_spec__16(v_b_1133_, v_factor_1131_, v_x0_1132_, v___x_1134_);
return v___x_1135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12___boxed(lean_object* v_L_1136_, lean_object* v_factor_1137_, lean_object* v_x0_1138_, lean_object* v_b_1139_){
_start:
{
double v_factor_boxed_1140_; double v_x0_boxed_1141_; double v_res_1142_; lean_object* v_r_1143_; 
v_factor_boxed_1140_ = lean_unbox_float(v_factor_1137_);
lean_dec_ref(v_factor_1137_);
v_x0_boxed_1141_ = lean_unbox_float(v_x0_1138_);
lean_dec_ref(v_x0_1138_);
v_res_1142_ = lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12(v_L_1136_, v_factor_boxed_1140_, v_x0_boxed_1141_, v_b_1139_);
v_r_1143_ = lean_box_float(v_res_1142_);
return v_r_1143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg(lean_object* v_range_1144_, lean_object* v_b_1145_, lean_object* v_i_1146_, lean_object* v___y_1147_){
_start:
{
lean_object* v_stop_1148_; lean_object* v_step_1149_; uint8_t v___x_1150_; 
v_stop_1148_ = lean_ctor_get(v_range_1144_, 1);
v_step_1149_ = lean_ctor_get(v_range_1144_, 2);
v___x_1150_ = lean_nat_dec_lt(v_i_1146_, v_stop_1148_);
if (v___x_1150_ == 0)
{
lean_object* v___x_1151_; lean_object* v___x_1152_; 
lean_dec(v_i_1146_);
v___x_1151_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1151_, 0, v_b_1145_);
lean_ctor_set(v___x_1151_, 1, v___y_1147_);
v___x_1152_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1152_, 0, v___x_1151_);
return v___x_1152_;
}
else
{
lean_object* v___x_1153_; 
v___x_1153_ = lp_TensorEngine_PrimCheck_nat(v___y_1147_);
if (lean_obj_tag(v___x_1153_) == 0)
{
lean_object* v_a_1154_; lean_object* v___x_1156_; uint8_t v_isShared_1157_; uint8_t v_isSharedCheck_1161_; 
lean_dec(v_i_1146_);
lean_dec_ref(v_b_1145_);
v_a_1154_ = lean_ctor_get(v___x_1153_, 0);
v_isSharedCheck_1161_ = !lean_is_exclusive(v___x_1153_);
if (v_isSharedCheck_1161_ == 0)
{
v___x_1156_ = v___x_1153_;
v_isShared_1157_ = v_isSharedCheck_1161_;
goto v_resetjp_1155_;
}
else
{
lean_inc(v_a_1154_);
lean_dec(v___x_1153_);
v___x_1156_ = lean_box(0);
v_isShared_1157_ = v_isSharedCheck_1161_;
goto v_resetjp_1155_;
}
v_resetjp_1155_:
{
lean_object* v___x_1159_; 
if (v_isShared_1157_ == 0)
{
v___x_1159_ = v___x_1156_;
goto v_reusejp_1158_;
}
else
{
lean_object* v_reuseFailAlloc_1160_; 
v_reuseFailAlloc_1160_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1160_, 0, v_a_1154_);
v___x_1159_ = v_reuseFailAlloc_1160_;
goto v_reusejp_1158_;
}
v_reusejp_1158_:
{
return v___x_1159_;
}
}
}
else
{
lean_object* v_a_1162_; lean_object* v_fst_1163_; lean_object* v_snd_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; 
v_a_1162_ = lean_ctor_get(v___x_1153_, 0);
lean_inc(v_a_1162_);
lean_dec_ref_known(v___x_1153_, 1);
v_fst_1163_ = lean_ctor_get(v_a_1162_, 0);
lean_inc(v_fst_1163_);
v_snd_1164_ = lean_ctor_get(v_a_1162_, 1);
lean_inc(v_snd_1164_);
lean_dec(v_a_1162_);
v___x_1165_ = lean_array_push(v_b_1145_, v_fst_1163_);
v___x_1166_ = lean_nat_add(v_i_1146_, v_step_1149_);
lean_dec(v_i_1146_);
v_b_1145_ = v___x_1165_;
v_i_1146_ = v___x_1166_;
v___y_1147_ = v_snd_1164_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg___boxed(lean_object* v_range_1168_, lean_object* v_b_1169_, lean_object* v_i_1170_, lean_object* v___y_1171_){
_start:
{
lean_object* v_res_1172_; 
v_res_1172_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg(v_range_1168_, v_b_1169_, v_i_1170_, v___y_1171_);
lean_dec_ref(v_range_1168_);
return v_res_1172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_1198_, lean_object* v_a_1199_){
_start:
{
lean_object* v___x_1200_; uint8_t v___x_1201_; 
v___x_1200_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_1201_ = lean_string_dec_eq(v_x_1198_, v___x_1200_);
if (v___x_1201_ == 0)
{
lean_object* v___x_1202_; uint8_t v___x_1203_; 
v___x_1202_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_1203_ = lean_string_dec_eq(v_x_1198_, v___x_1202_);
if (v___x_1203_ == 0)
{
lean_object* v___x_1204_; uint8_t v___x_1205_; 
v___x_1204_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_1205_ = lean_string_dec_eq(v_x_1198_, v___x_1204_);
if (v___x_1205_ == 0)
{
lean_object* v___x_1206_; uint8_t v___x_1207_; 
v___x_1206_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_1207_ = lean_string_dec_eq(v_x_1198_, v___x_1206_);
if (v___x_1207_ == 0)
{
lean_object* v___x_1208_; uint8_t v___x_1209_; 
v___x_1208_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___x_1209_ = lean_string_dec_eq(v_x_1198_, v___x_1208_);
if (v___x_1209_ == 0)
{
lean_object* v___x_1210_; uint8_t v___x_1211_; 
v___x_1210_ = ((lean_object*)(lp_TensorEngine_run___closed__5));
v___x_1211_ = lean_string_dec_eq(v_x_1198_, v___x_1210_);
if (v___x_1211_ == 0)
{
lean_object* v___x_1212_; uint8_t v___x_1213_; 
v___x_1212_ = ((lean_object*)(lp_TensorEngine_run___closed__6));
v___x_1213_ = lean_string_dec_eq(v_x_1198_, v___x_1212_);
if (v___x_1213_ == 0)
{
lean_object* v___x_1214_; uint8_t v___x_1215_; 
v___x_1214_ = ((lean_object*)(lp_TensorEngine_run___closed__7));
v___x_1215_ = lean_string_dec_eq(v_x_1198_, v___x_1214_);
if (v___x_1215_ == 0)
{
lean_object* v___x_1216_; uint8_t v___x_1217_; 
v___x_1216_ = ((lean_object*)(lp_TensorEngine_run___closed__8));
v___x_1217_ = lean_string_dec_eq(v_x_1198_, v___x_1216_);
if (v___x_1217_ == 0)
{
lean_object* v___x_1218_; uint8_t v___x_1219_; 
v___x_1218_ = ((lean_object*)(lp_TensorEngine_run___closed__9));
v___x_1219_ = lean_string_dec_eq(v_x_1198_, v___x_1218_);
if (v___x_1219_ == 0)
{
lean_object* v___x_1220_; uint8_t v___x_1221_; 
v___x_1220_ = ((lean_object*)(lp_TensorEngine_run___closed__10));
v___x_1221_ = lean_string_dec_eq(v_x_1198_, v___x_1220_);
if (v___x_1221_ == 0)
{
lean_object* v___x_1222_; uint8_t v___x_1223_; 
v___x_1222_ = ((lean_object*)(lp_TensorEngine_run___closed__11));
v___x_1223_ = lean_string_dec_eq(v_x_1198_, v___x_1222_);
if (v___x_1223_ == 0)
{
lean_object* v___x_1224_; uint8_t v___x_1225_; 
v___x_1224_ = ((lean_object*)(lp_TensorEngine_run___closed__12));
v___x_1225_ = lean_string_dec_eq(v_x_1198_, v___x_1224_);
if (v___x_1225_ == 0)
{
lean_object* v___x_1226_; uint8_t v___x_1227_; 
v___x_1226_ = ((lean_object*)(lp_TensorEngine_run___closed__13));
v___x_1227_ = lean_string_dec_eq(v_x_1198_, v___x_1226_);
if (v___x_1227_ == 0)
{
lean_object* v___x_1228_; uint8_t v___x_1229_; 
v___x_1228_ = ((lean_object*)(lp_TensorEngine_run___closed__14));
v___x_1229_ = lean_string_dec_eq(v_x_1198_, v___x_1228_);
if (v___x_1229_ == 0)
{
lean_object* v___x_1230_; uint8_t v___x_1231_; 
v___x_1230_ = ((lean_object*)(lp_TensorEngine_run___closed__15));
v___x_1231_ = lean_string_dec_eq(v_x_1198_, v___x_1230_);
if (v___x_1231_ == 0)
{
lean_object* v___x_1232_; uint8_t v___x_1233_; 
v___x_1232_ = ((lean_object*)(lp_TensorEngine_run___closed__16));
v___x_1233_ = lean_string_dec_eq(v_x_1198_, v___x_1232_);
if (v___x_1233_ == 0)
{
lean_object* v___x_1234_; uint8_t v___x_1235_; 
v___x_1234_ = ((lean_object*)(lp_TensorEngine_run___closed__17));
v___x_1235_ = lean_string_dec_eq(v_x_1198_, v___x_1234_);
if (v___x_1235_ == 0)
{
lean_object* v___x_1236_; uint8_t v___x_1237_; 
v___x_1236_ = ((lean_object*)(lp_TensorEngine_run___closed__18));
v___x_1237_ = lean_string_dec_eq(v_x_1198_, v___x_1236_);
if (v___x_1237_ == 0)
{
lean_object* v___x_1238_; lean_object* v___x_1239_; lean_object* v___x_1240_; lean_object* v___x_1241_; lean_object* v___x_1242_; 
lean_dec(v_a_1199_);
v___x_1238_ = ((lean_object*)(lp_TensorEngine_run___closed__19));
v___x_1239_ = lean_string_append(v___x_1238_, v_x_1198_);
v___x_1240_ = ((lean_object*)(lp_TensorEngine_activation___closed__8));
v___x_1241_ = lean_string_append(v___x_1239_, v___x_1240_);
v___x_1242_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1242_, 0, v___x_1241_);
return v___x_1242_;
}
else
{
lean_object* v___x_1243_; 
v___x_1243_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1243_) == 0)
{
lean_object* v_a_1244_; lean_object* v___x_1246_; uint8_t v_isShared_1247_; uint8_t v_isSharedCheck_1251_; 
v_a_1244_ = lean_ctor_get(v___x_1243_, 0);
v_isSharedCheck_1251_ = !lean_is_exclusive(v___x_1243_);
if (v_isSharedCheck_1251_ == 0)
{
v___x_1246_ = v___x_1243_;
v_isShared_1247_ = v_isSharedCheck_1251_;
goto v_resetjp_1245_;
}
else
{
lean_inc(v_a_1244_);
lean_dec(v___x_1243_);
v___x_1246_ = lean_box(0);
v_isShared_1247_ = v_isSharedCheck_1251_;
goto v_resetjp_1245_;
}
v_resetjp_1245_:
{
lean_object* v___x_1249_; 
if (v_isShared_1247_ == 0)
{
v___x_1249_ = v___x_1246_;
goto v_reusejp_1248_;
}
else
{
lean_object* v_reuseFailAlloc_1250_; 
v_reuseFailAlloc_1250_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1250_, 0, v_a_1244_);
v___x_1249_ = v_reuseFailAlloc_1250_;
goto v_reusejp_1248_;
}
v_reusejp_1248_:
{
return v___x_1249_;
}
}
}
else
{
lean_object* v_a_1252_; lean_object* v_fst_1253_; lean_object* v_snd_1254_; lean_object* v___x_1255_; 
v_a_1252_ = lean_ctor_get(v___x_1243_, 0);
lean_inc(v_a_1252_);
lean_dec_ref_known(v___x_1243_, 1);
v_fst_1253_ = lean_ctor_get(v_a_1252_, 0);
lean_inc(v_fst_1253_);
v_snd_1254_ = lean_ctor_get(v_a_1252_, 1);
lean_inc(v_snd_1254_);
lean_dec(v_a_1252_);
v___x_1255_ = lp_TensorEngine_PrimCheck_nat(v_snd_1254_);
if (lean_obj_tag(v___x_1255_) == 0)
{
lean_object* v_a_1256_; lean_object* v___x_1258_; uint8_t v_isShared_1259_; uint8_t v_isSharedCheck_1263_; 
lean_dec(v_fst_1253_);
v_a_1256_ = lean_ctor_get(v___x_1255_, 0);
v_isSharedCheck_1263_ = !lean_is_exclusive(v___x_1255_);
if (v_isSharedCheck_1263_ == 0)
{
v___x_1258_ = v___x_1255_;
v_isShared_1259_ = v_isSharedCheck_1263_;
goto v_resetjp_1257_;
}
else
{
lean_inc(v_a_1256_);
lean_dec(v___x_1255_);
v___x_1258_ = lean_box(0);
v_isShared_1259_ = v_isSharedCheck_1263_;
goto v_resetjp_1257_;
}
v_resetjp_1257_:
{
lean_object* v___x_1261_; 
if (v_isShared_1259_ == 0)
{
v___x_1261_ = v___x_1258_;
goto v_reusejp_1260_;
}
else
{
lean_object* v_reuseFailAlloc_1262_; 
v_reuseFailAlloc_1262_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1262_, 0, v_a_1256_);
v___x_1261_ = v_reuseFailAlloc_1262_;
goto v_reusejp_1260_;
}
v_reusejp_1260_:
{
return v___x_1261_;
}
}
}
else
{
lean_object* v_a_1264_; lean_object* v_fst_1265_; lean_object* v_snd_1266_; lean_object* v___x_1267_; 
v_a_1264_ = lean_ctor_get(v___x_1255_, 0);
lean_inc(v_a_1264_);
lean_dec_ref_known(v___x_1255_, 1);
v_fst_1265_ = lean_ctor_get(v_a_1264_, 0);
lean_inc_n(v_fst_1265_, 2);
v_snd_1266_ = lean_ctor_get(v_a_1264_, 1);
lean_inc(v_snd_1266_);
lean_dec(v_a_1264_);
v___x_1267_ = lp_TensorEngine_PrimCheck_matrix(v_fst_1253_, v_fst_1265_, v_snd_1266_);
if (lean_obj_tag(v___x_1267_) == 0)
{
lean_object* v_a_1268_; lean_object* v___x_1270_; uint8_t v_isShared_1271_; uint8_t v_isSharedCheck_1275_; 
lean_dec(v_fst_1265_);
lean_dec(v_fst_1253_);
v_a_1268_ = lean_ctor_get(v___x_1267_, 0);
v_isSharedCheck_1275_ = !lean_is_exclusive(v___x_1267_);
if (v_isSharedCheck_1275_ == 0)
{
v___x_1270_ = v___x_1267_;
v_isShared_1271_ = v_isSharedCheck_1275_;
goto v_resetjp_1269_;
}
else
{
lean_inc(v_a_1268_);
lean_dec(v___x_1267_);
v___x_1270_ = lean_box(0);
v_isShared_1271_ = v_isSharedCheck_1275_;
goto v_resetjp_1269_;
}
v_resetjp_1269_:
{
lean_object* v___x_1273_; 
if (v_isShared_1271_ == 0)
{
v___x_1273_ = v___x_1270_;
goto v_reusejp_1272_;
}
else
{
lean_object* v_reuseFailAlloc_1274_; 
v_reuseFailAlloc_1274_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1274_, 0, v_a_1268_);
v___x_1273_ = v_reuseFailAlloc_1274_;
goto v_reusejp_1272_;
}
v_reusejp_1272_:
{
return v___x_1273_;
}
}
}
else
{
lean_object* v_a_1276_; lean_object* v_fst_1277_; lean_object* v_snd_1278_; lean_object* v___x_1279_; 
v_a_1276_ = lean_ctor_get(v___x_1267_, 0);
lean_inc(v_a_1276_);
lean_dec_ref_known(v___x_1267_, 1);
v_fst_1277_ = lean_ctor_get(v_a_1276_, 0);
lean_inc(v_fst_1277_);
v_snd_1278_ = lean_ctor_get(v_a_1276_, 1);
lean_inc(v_snd_1278_);
lean_dec(v_a_1276_);
lean_inc(v_fst_1265_);
v___x_1279_ = lp_TensorEngine_PrimCheck_matrix(v_fst_1253_, v_fst_1265_, v_snd_1278_);
if (lean_obj_tag(v___x_1279_) == 0)
{
lean_object* v_a_1280_; lean_object* v___x_1282_; uint8_t v_isShared_1283_; uint8_t v_isSharedCheck_1287_; 
lean_dec(v_fst_1277_);
lean_dec(v_fst_1265_);
lean_dec(v_fst_1253_);
v_a_1280_ = lean_ctor_get(v___x_1279_, 0);
v_isSharedCheck_1287_ = !lean_is_exclusive(v___x_1279_);
if (v_isSharedCheck_1287_ == 0)
{
v___x_1282_ = v___x_1279_;
v_isShared_1283_ = v_isSharedCheck_1287_;
goto v_resetjp_1281_;
}
else
{
lean_inc(v_a_1280_);
lean_dec(v___x_1279_);
v___x_1282_ = lean_box(0);
v_isShared_1283_ = v_isSharedCheck_1287_;
goto v_resetjp_1281_;
}
v_resetjp_1281_:
{
lean_object* v___x_1285_; 
if (v_isShared_1283_ == 0)
{
v___x_1285_ = v___x_1282_;
goto v_reusejp_1284_;
}
else
{
lean_object* v_reuseFailAlloc_1286_; 
v_reuseFailAlloc_1286_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1286_, 0, v_a_1280_);
v___x_1285_ = v_reuseFailAlloc_1286_;
goto v_reusejp_1284_;
}
v_reusejp_1284_:
{
return v___x_1285_;
}
}
}
else
{
lean_object* v_a_1288_; lean_object* v___x_1290_; uint8_t v_isShared_1291_; uint8_t v_isSharedCheck_1306_; 
v_a_1288_ = lean_ctor_get(v___x_1279_, 0);
v_isSharedCheck_1306_ = !lean_is_exclusive(v___x_1279_);
if (v_isSharedCheck_1306_ == 0)
{
v___x_1290_ = v___x_1279_;
v_isShared_1291_ = v_isSharedCheck_1306_;
goto v_resetjp_1289_;
}
else
{
lean_inc(v_a_1288_);
lean_dec(v___x_1279_);
v___x_1290_ = lean_box(0);
v_isShared_1291_ = v_isSharedCheck_1306_;
goto v_resetjp_1289_;
}
v_resetjp_1289_:
{
lean_object* v_fst_1292_; lean_object* v_snd_1293_; lean_object* v___x_1295_; uint8_t v_isShared_1296_; uint8_t v_isSharedCheck_1305_; 
v_fst_1292_ = lean_ctor_get(v_a_1288_, 0);
v_snd_1293_ = lean_ctor_get(v_a_1288_, 1);
v_isSharedCheck_1305_ = !lean_is_exclusive(v_a_1288_);
if (v_isSharedCheck_1305_ == 0)
{
v___x_1295_ = v_a_1288_;
v_isShared_1296_ = v_isSharedCheck_1305_;
goto v_resetjp_1294_;
}
else
{
lean_inc(v_snd_1293_);
lean_inc(v_fst_1292_);
lean_dec(v_a_1288_);
v___x_1295_ = lean_box(0);
v_isShared_1296_ = v_isSharedCheck_1305_;
goto v_resetjp_1294_;
}
v_resetjp_1294_:
{
lean_object* v___f_1297_; lean_object* v___x_1298_; lean_object* v___x_1300_; 
v___f_1297_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 4, 3);
lean_closure_set(v___f_1297_, 0, v_fst_1253_);
lean_closure_set(v___f_1297_, 1, v_fst_1277_);
lean_closure_set(v___f_1297_, 2, v_fst_1292_);
v___x_1298_ = lp_TensorEngine_PrimCheck_values(v_fst_1265_, v___f_1297_);
if (v_isShared_1296_ == 0)
{
lean_ctor_set(v___x_1295_, 0, v___x_1298_);
v___x_1300_ = v___x_1295_;
goto v_reusejp_1299_;
}
else
{
lean_object* v_reuseFailAlloc_1304_; 
v_reuseFailAlloc_1304_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1304_, 0, v___x_1298_);
lean_ctor_set(v_reuseFailAlloc_1304_, 1, v_snd_1293_);
v___x_1300_ = v_reuseFailAlloc_1304_;
goto v_reusejp_1299_;
}
v_reusejp_1299_:
{
lean_object* v___x_1302_; 
if (v_isShared_1291_ == 0)
{
lean_ctor_set(v___x_1290_, 0, v___x_1300_);
v___x_1302_ = v___x_1290_;
goto v_reusejp_1301_;
}
else
{
lean_object* v_reuseFailAlloc_1303_; 
v_reuseFailAlloc_1303_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1303_, 0, v___x_1300_);
v___x_1302_ = v_reuseFailAlloc_1303_;
goto v_reusejp_1301_;
}
v_reusejp_1301_:
{
return v___x_1302_;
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
lean_object* v___x_1307_; 
v___x_1307_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1307_) == 0)
{
lean_object* v_a_1308_; lean_object* v___x_1310_; uint8_t v_isShared_1311_; uint8_t v_isSharedCheck_1315_; 
v_a_1308_ = lean_ctor_get(v___x_1307_, 0);
v_isSharedCheck_1315_ = !lean_is_exclusive(v___x_1307_);
if (v_isSharedCheck_1315_ == 0)
{
v___x_1310_ = v___x_1307_;
v_isShared_1311_ = v_isSharedCheck_1315_;
goto v_resetjp_1309_;
}
else
{
lean_inc(v_a_1308_);
lean_dec(v___x_1307_);
v___x_1310_ = lean_box(0);
v_isShared_1311_ = v_isSharedCheck_1315_;
goto v_resetjp_1309_;
}
v_resetjp_1309_:
{
lean_object* v___x_1313_; 
if (v_isShared_1311_ == 0)
{
v___x_1313_ = v___x_1310_;
goto v_reusejp_1312_;
}
else
{
lean_object* v_reuseFailAlloc_1314_; 
v_reuseFailAlloc_1314_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1314_, 0, v_a_1308_);
v___x_1313_ = v_reuseFailAlloc_1314_;
goto v_reusejp_1312_;
}
v_reusejp_1312_:
{
return v___x_1313_;
}
}
}
else
{
lean_object* v_a_1316_; lean_object* v_fst_1317_; lean_object* v_snd_1318_; lean_object* v___x_1319_; 
v_a_1316_ = lean_ctor_get(v___x_1307_, 0);
lean_inc(v_a_1316_);
lean_dec_ref_known(v___x_1307_, 1);
v_fst_1317_ = lean_ctor_get(v_a_1316_, 0);
lean_inc(v_fst_1317_);
v_snd_1318_ = lean_ctor_get(v_a_1316_, 1);
lean_inc(v_snd_1318_);
lean_dec(v_a_1316_);
v___x_1319_ = lp_TensorEngine_PrimCheck_nat(v_snd_1318_);
if (lean_obj_tag(v___x_1319_) == 0)
{
lean_object* v_a_1320_; lean_object* v___x_1322_; uint8_t v_isShared_1323_; uint8_t v_isSharedCheck_1327_; 
lean_dec(v_fst_1317_);
v_a_1320_ = lean_ctor_get(v___x_1319_, 0);
v_isSharedCheck_1327_ = !lean_is_exclusive(v___x_1319_);
if (v_isSharedCheck_1327_ == 0)
{
v___x_1322_ = v___x_1319_;
v_isShared_1323_ = v_isSharedCheck_1327_;
goto v_resetjp_1321_;
}
else
{
lean_inc(v_a_1320_);
lean_dec(v___x_1319_);
v___x_1322_ = lean_box(0);
v_isShared_1323_ = v_isSharedCheck_1327_;
goto v_resetjp_1321_;
}
v_resetjp_1321_:
{
lean_object* v___x_1325_; 
if (v_isShared_1323_ == 0)
{
v___x_1325_ = v___x_1322_;
goto v_reusejp_1324_;
}
else
{
lean_object* v_reuseFailAlloc_1326_; 
v_reuseFailAlloc_1326_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1326_, 0, v_a_1320_);
v___x_1325_ = v_reuseFailAlloc_1326_;
goto v_reusejp_1324_;
}
v_reusejp_1324_:
{
return v___x_1325_;
}
}
}
else
{
lean_object* v_a_1328_; lean_object* v_fst_1329_; lean_object* v_snd_1330_; lean_object* v___x_1331_; 
v_a_1328_ = lean_ctor_get(v___x_1319_, 0);
lean_inc(v_a_1328_);
lean_dec_ref_known(v___x_1319_, 1);
v_fst_1329_ = lean_ctor_get(v_a_1328_, 0);
lean_inc_n(v_fst_1329_, 2);
v_snd_1330_ = lean_ctor_get(v_a_1328_, 1);
lean_inc(v_snd_1330_);
lean_dec(v_a_1328_);
v___x_1331_ = lp_TensorEngine_PrimCheck_matrix(v_fst_1317_, v_fst_1329_, v_snd_1330_);
if (lean_obj_tag(v___x_1331_) == 0)
{
lean_object* v_a_1332_; lean_object* v___x_1334_; uint8_t v_isShared_1335_; uint8_t v_isSharedCheck_1339_; 
lean_dec(v_fst_1329_);
lean_dec(v_fst_1317_);
v_a_1332_ = lean_ctor_get(v___x_1331_, 0);
v_isSharedCheck_1339_ = !lean_is_exclusive(v___x_1331_);
if (v_isSharedCheck_1339_ == 0)
{
v___x_1334_ = v___x_1331_;
v_isShared_1335_ = v_isSharedCheck_1339_;
goto v_resetjp_1333_;
}
else
{
lean_inc(v_a_1332_);
lean_dec(v___x_1331_);
v___x_1334_ = lean_box(0);
v_isShared_1335_ = v_isSharedCheck_1339_;
goto v_resetjp_1333_;
}
v_resetjp_1333_:
{
lean_object* v___x_1337_; 
if (v_isShared_1335_ == 0)
{
v___x_1337_ = v___x_1334_;
goto v_reusejp_1336_;
}
else
{
lean_object* v_reuseFailAlloc_1338_; 
v_reuseFailAlloc_1338_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1338_, 0, v_a_1332_);
v___x_1337_ = v_reuseFailAlloc_1338_;
goto v_reusejp_1336_;
}
v_reusejp_1336_:
{
return v___x_1337_;
}
}
}
else
{
lean_object* v_a_1340_; lean_object* v___x_1342_; uint8_t v_isShared_1343_; uint8_t v_isSharedCheck_1358_; 
v_a_1340_ = lean_ctor_get(v___x_1331_, 0);
v_isSharedCheck_1358_ = !lean_is_exclusive(v___x_1331_);
if (v_isSharedCheck_1358_ == 0)
{
v___x_1342_ = v___x_1331_;
v_isShared_1343_ = v_isSharedCheck_1358_;
goto v_resetjp_1341_;
}
else
{
lean_inc(v_a_1340_);
lean_dec(v___x_1331_);
v___x_1342_ = lean_box(0);
v_isShared_1343_ = v_isSharedCheck_1358_;
goto v_resetjp_1341_;
}
v_resetjp_1341_:
{
lean_object* v_fst_1344_; lean_object* v_snd_1345_; lean_object* v___x_1347_; uint8_t v_isShared_1348_; uint8_t v_isSharedCheck_1357_; 
v_fst_1344_ = lean_ctor_get(v_a_1340_, 0);
v_snd_1345_ = lean_ctor_get(v_a_1340_, 1);
v_isSharedCheck_1357_ = !lean_is_exclusive(v_a_1340_);
if (v_isSharedCheck_1357_ == 0)
{
v___x_1347_ = v_a_1340_;
v_isShared_1348_ = v_isSharedCheck_1357_;
goto v_resetjp_1346_;
}
else
{
lean_inc(v_snd_1345_);
lean_inc(v_fst_1344_);
lean_dec(v_a_1340_);
v___x_1347_ = lean_box(0);
v_isShared_1348_ = v_isSharedCheck_1357_;
goto v_resetjp_1346_;
}
v_resetjp_1346_:
{
lean_object* v___f_1349_; lean_object* v___x_1350_; lean_object* v___x_1352_; 
v___f_1349_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__1___boxed), 3, 2);
lean_closure_set(v___f_1349_, 0, v_fst_1317_);
lean_closure_set(v___f_1349_, 1, v_fst_1344_);
v___x_1350_ = lp_TensorEngine_PrimCheck_values(v_fst_1329_, v___f_1349_);
if (v_isShared_1348_ == 0)
{
lean_ctor_set(v___x_1347_, 0, v___x_1350_);
v___x_1352_ = v___x_1347_;
goto v_reusejp_1351_;
}
else
{
lean_object* v_reuseFailAlloc_1356_; 
v_reuseFailAlloc_1356_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1356_, 0, v___x_1350_);
lean_ctor_set(v_reuseFailAlloc_1356_, 1, v_snd_1345_);
v___x_1352_ = v_reuseFailAlloc_1356_;
goto v_reusejp_1351_;
}
v_reusejp_1351_:
{
lean_object* v___x_1354_; 
if (v_isShared_1343_ == 0)
{
lean_ctor_set(v___x_1342_, 0, v___x_1352_);
v___x_1354_ = v___x_1342_;
goto v_reusejp_1353_;
}
else
{
lean_object* v_reuseFailAlloc_1355_; 
v_reuseFailAlloc_1355_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1355_, 0, v___x_1352_);
v___x_1354_ = v_reuseFailAlloc_1355_;
goto v_reusejp_1353_;
}
v_reusejp_1353_:
{
return v___x_1354_;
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
lean_object* v___x_1359_; 
v___x_1359_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1359_) == 0)
{
lean_object* v_a_1360_; lean_object* v___x_1362_; uint8_t v_isShared_1363_; uint8_t v_isSharedCheck_1367_; 
v_a_1360_ = lean_ctor_get(v___x_1359_, 0);
v_isSharedCheck_1367_ = !lean_is_exclusive(v___x_1359_);
if (v_isSharedCheck_1367_ == 0)
{
v___x_1362_ = v___x_1359_;
v_isShared_1363_ = v_isSharedCheck_1367_;
goto v_resetjp_1361_;
}
else
{
lean_inc(v_a_1360_);
lean_dec(v___x_1359_);
v___x_1362_ = lean_box(0);
v_isShared_1363_ = v_isSharedCheck_1367_;
goto v_resetjp_1361_;
}
v_resetjp_1361_:
{
lean_object* v___x_1365_; 
if (v_isShared_1363_ == 0)
{
v___x_1365_ = v___x_1362_;
goto v_reusejp_1364_;
}
else
{
lean_object* v_reuseFailAlloc_1366_; 
v_reuseFailAlloc_1366_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1366_, 0, v_a_1360_);
v___x_1365_ = v_reuseFailAlloc_1366_;
goto v_reusejp_1364_;
}
v_reusejp_1364_:
{
return v___x_1365_;
}
}
}
else
{
lean_object* v_a_1368_; lean_object* v_fst_1369_; lean_object* v_snd_1370_; lean_object* v___x_1371_; 
v_a_1368_ = lean_ctor_get(v___x_1359_, 0);
lean_inc(v_a_1368_);
lean_dec_ref_known(v___x_1359_, 1);
v_fst_1369_ = lean_ctor_get(v_a_1368_, 0);
lean_inc(v_fst_1369_);
v_snd_1370_ = lean_ctor_get(v_a_1368_, 1);
lean_inc(v_snd_1370_);
lean_dec(v_a_1368_);
v___x_1371_ = lp_TensorEngine_PrimCheck_nat(v_snd_1370_);
if (lean_obj_tag(v___x_1371_) == 0)
{
lean_object* v_a_1372_; lean_object* v___x_1374_; uint8_t v_isShared_1375_; uint8_t v_isSharedCheck_1379_; 
lean_dec(v_fst_1369_);
v_a_1372_ = lean_ctor_get(v___x_1371_, 0);
v_isSharedCheck_1379_ = !lean_is_exclusive(v___x_1371_);
if (v_isSharedCheck_1379_ == 0)
{
v___x_1374_ = v___x_1371_;
v_isShared_1375_ = v_isSharedCheck_1379_;
goto v_resetjp_1373_;
}
else
{
lean_inc(v_a_1372_);
lean_dec(v___x_1371_);
v___x_1374_ = lean_box(0);
v_isShared_1375_ = v_isSharedCheck_1379_;
goto v_resetjp_1373_;
}
v_resetjp_1373_:
{
lean_object* v___x_1377_; 
if (v_isShared_1375_ == 0)
{
v___x_1377_ = v___x_1374_;
goto v_reusejp_1376_;
}
else
{
lean_object* v_reuseFailAlloc_1378_; 
v_reuseFailAlloc_1378_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1378_, 0, v_a_1372_);
v___x_1377_ = v_reuseFailAlloc_1378_;
goto v_reusejp_1376_;
}
v_reusejp_1376_:
{
return v___x_1377_;
}
}
}
else
{
lean_object* v_a_1380_; lean_object* v_fst_1381_; lean_object* v_snd_1382_; lean_object* v___x_1383_; 
v_a_1380_ = lean_ctor_get(v___x_1371_, 0);
lean_inc(v_a_1380_);
lean_dec_ref_known(v___x_1371_, 1);
v_fst_1381_ = lean_ctor_get(v_a_1380_, 0);
lean_inc_n(v_fst_1381_, 2);
v_snd_1382_ = lean_ctor_get(v_a_1380_, 1);
lean_inc(v_snd_1382_);
lean_dec(v_a_1380_);
v___x_1383_ = lp_TensorEngine_PrimCheck_matrix(v_fst_1369_, v_fst_1381_, v_snd_1382_);
if (lean_obj_tag(v___x_1383_) == 0)
{
lean_object* v_a_1384_; lean_object* v___x_1386_; uint8_t v_isShared_1387_; uint8_t v_isSharedCheck_1391_; 
lean_dec(v_fst_1381_);
lean_dec(v_fst_1369_);
v_a_1384_ = lean_ctor_get(v___x_1383_, 0);
v_isSharedCheck_1391_ = !lean_is_exclusive(v___x_1383_);
if (v_isSharedCheck_1391_ == 0)
{
v___x_1386_ = v___x_1383_;
v_isShared_1387_ = v_isSharedCheck_1391_;
goto v_resetjp_1385_;
}
else
{
lean_inc(v_a_1384_);
lean_dec(v___x_1383_);
v___x_1386_ = lean_box(0);
v_isShared_1387_ = v_isSharedCheck_1391_;
goto v_resetjp_1385_;
}
v_resetjp_1385_:
{
lean_object* v___x_1389_; 
if (v_isShared_1387_ == 0)
{
v___x_1389_ = v___x_1386_;
goto v_reusejp_1388_;
}
else
{
lean_object* v_reuseFailAlloc_1390_; 
v_reuseFailAlloc_1390_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1390_, 0, v_a_1384_);
v___x_1389_ = v_reuseFailAlloc_1390_;
goto v_reusejp_1388_;
}
v_reusejp_1388_:
{
return v___x_1389_;
}
}
}
else
{
lean_object* v_a_1392_; lean_object* v___x_1394_; uint8_t v_isShared_1395_; uint8_t v_isSharedCheck_1410_; 
v_a_1392_ = lean_ctor_get(v___x_1383_, 0);
v_isSharedCheck_1410_ = !lean_is_exclusive(v___x_1383_);
if (v_isSharedCheck_1410_ == 0)
{
v___x_1394_ = v___x_1383_;
v_isShared_1395_ = v_isSharedCheck_1410_;
goto v_resetjp_1393_;
}
else
{
lean_inc(v_a_1392_);
lean_dec(v___x_1383_);
v___x_1394_ = lean_box(0);
v_isShared_1395_ = v_isSharedCheck_1410_;
goto v_resetjp_1393_;
}
v_resetjp_1393_:
{
lean_object* v_fst_1396_; lean_object* v_snd_1397_; lean_object* v___x_1399_; uint8_t v_isShared_1400_; uint8_t v_isSharedCheck_1409_; 
v_fst_1396_ = lean_ctor_get(v_a_1392_, 0);
v_snd_1397_ = lean_ctor_get(v_a_1392_, 1);
v_isSharedCheck_1409_ = !lean_is_exclusive(v_a_1392_);
if (v_isSharedCheck_1409_ == 0)
{
v___x_1399_ = v_a_1392_;
v_isShared_1400_ = v_isSharedCheck_1409_;
goto v_resetjp_1398_;
}
else
{
lean_inc(v_snd_1397_);
lean_inc(v_fst_1396_);
lean_dec(v_a_1392_);
v___x_1399_ = lean_box(0);
v_isShared_1400_ = v_isSharedCheck_1409_;
goto v_resetjp_1398_;
}
v_resetjp_1398_:
{
lean_object* v___f_1401_; lean_object* v___x_1402_; lean_object* v___x_1404_; 
v___f_1401_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__2___boxed), 3, 2);
lean_closure_set(v___f_1401_, 0, v_fst_1381_);
lean_closure_set(v___f_1401_, 1, v_fst_1396_);
v___x_1402_ = lp_TensorEngine_PrimCheck_values(v_fst_1369_, v___f_1401_);
if (v_isShared_1400_ == 0)
{
lean_ctor_set(v___x_1399_, 0, v___x_1402_);
v___x_1404_ = v___x_1399_;
goto v_reusejp_1403_;
}
else
{
lean_object* v_reuseFailAlloc_1408_; 
v_reuseFailAlloc_1408_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1408_, 0, v___x_1402_);
lean_ctor_set(v_reuseFailAlloc_1408_, 1, v_snd_1397_);
v___x_1404_ = v_reuseFailAlloc_1408_;
goto v_reusejp_1403_;
}
v_reusejp_1403_:
{
lean_object* v___x_1406_; 
if (v_isShared_1395_ == 0)
{
lean_ctor_set(v___x_1394_, 0, v___x_1404_);
v___x_1406_ = v___x_1394_;
goto v_reusejp_1405_;
}
else
{
lean_object* v_reuseFailAlloc_1407_; 
v_reuseFailAlloc_1407_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1407_, 0, v___x_1404_);
v___x_1406_ = v_reuseFailAlloc_1407_;
goto v_reusejp_1405_;
}
v_reusejp_1405_:
{
return v___x_1406_;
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
lean_object* v___x_1411_; 
v___x_1411_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1411_) == 0)
{
lean_object* v_a_1412_; lean_object* v___x_1414_; uint8_t v_isShared_1415_; uint8_t v_isSharedCheck_1419_; 
v_a_1412_ = lean_ctor_get(v___x_1411_, 0);
v_isSharedCheck_1419_ = !lean_is_exclusive(v___x_1411_);
if (v_isSharedCheck_1419_ == 0)
{
v___x_1414_ = v___x_1411_;
v_isShared_1415_ = v_isSharedCheck_1419_;
goto v_resetjp_1413_;
}
else
{
lean_inc(v_a_1412_);
lean_dec(v___x_1411_);
v___x_1414_ = lean_box(0);
v_isShared_1415_ = v_isSharedCheck_1419_;
goto v_resetjp_1413_;
}
v_resetjp_1413_:
{
lean_object* v___x_1417_; 
if (v_isShared_1415_ == 0)
{
v___x_1417_ = v___x_1414_;
goto v_reusejp_1416_;
}
else
{
lean_object* v_reuseFailAlloc_1418_; 
v_reuseFailAlloc_1418_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1418_, 0, v_a_1412_);
v___x_1417_ = v_reuseFailAlloc_1418_;
goto v_reusejp_1416_;
}
v_reusejp_1416_:
{
return v___x_1417_;
}
}
}
else
{
lean_object* v_a_1420_; lean_object* v_fst_1421_; lean_object* v_snd_1422_; lean_object* v___x_1423_; 
v_a_1420_ = lean_ctor_get(v___x_1411_, 0);
lean_inc(v_a_1420_);
lean_dec_ref_known(v___x_1411_, 1);
v_fst_1421_ = lean_ctor_get(v_a_1420_, 0);
lean_inc(v_fst_1421_);
v_snd_1422_ = lean_ctor_get(v_a_1420_, 1);
lean_inc(v_snd_1422_);
lean_dec(v_a_1420_);
v___x_1423_ = lp_TensorEngine_PrimCheck_nat(v_snd_1422_);
if (lean_obj_tag(v___x_1423_) == 0)
{
lean_object* v_a_1424_; lean_object* v___x_1426_; uint8_t v_isShared_1427_; uint8_t v_isSharedCheck_1431_; 
lean_dec(v_fst_1421_);
v_a_1424_ = lean_ctor_get(v___x_1423_, 0);
v_isSharedCheck_1431_ = !lean_is_exclusive(v___x_1423_);
if (v_isSharedCheck_1431_ == 0)
{
v___x_1426_ = v___x_1423_;
v_isShared_1427_ = v_isSharedCheck_1431_;
goto v_resetjp_1425_;
}
else
{
lean_inc(v_a_1424_);
lean_dec(v___x_1423_);
v___x_1426_ = lean_box(0);
v_isShared_1427_ = v_isSharedCheck_1431_;
goto v_resetjp_1425_;
}
v_resetjp_1425_:
{
lean_object* v___x_1429_; 
if (v_isShared_1427_ == 0)
{
v___x_1429_ = v___x_1426_;
goto v_reusejp_1428_;
}
else
{
lean_object* v_reuseFailAlloc_1430_; 
v_reuseFailAlloc_1430_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1430_, 0, v_a_1424_);
v___x_1429_ = v_reuseFailAlloc_1430_;
goto v_reusejp_1428_;
}
v_reusejp_1428_:
{
return v___x_1429_;
}
}
}
else
{
lean_object* v_a_1432_; lean_object* v_fst_1433_; lean_object* v_snd_1434_; lean_object* v___x_1435_; 
v_a_1432_ = lean_ctor_get(v___x_1423_, 0);
lean_inc(v_a_1432_);
lean_dec_ref_known(v___x_1423_, 1);
v_fst_1433_ = lean_ctor_get(v_a_1432_, 0);
lean_inc(v_fst_1433_);
v_snd_1434_ = lean_ctor_get(v_a_1432_, 1);
lean_inc(v_snd_1434_);
lean_dec(v_a_1432_);
lean_inc(v_fst_1421_);
v___x_1435_ = lp_TensorEngine_PrimCheck_vector(v_fst_1421_, v_snd_1434_);
if (lean_obj_tag(v___x_1435_) == 0)
{
lean_object* v_a_1436_; lean_object* v___x_1438_; uint8_t v_isShared_1439_; uint8_t v_isSharedCheck_1443_; 
lean_dec(v_fst_1433_);
lean_dec(v_fst_1421_);
v_a_1436_ = lean_ctor_get(v___x_1435_, 0);
v_isSharedCheck_1443_ = !lean_is_exclusive(v___x_1435_);
if (v_isSharedCheck_1443_ == 0)
{
v___x_1438_ = v___x_1435_;
v_isShared_1439_ = v_isSharedCheck_1443_;
goto v_resetjp_1437_;
}
else
{
lean_inc(v_a_1436_);
lean_dec(v___x_1435_);
v___x_1438_ = lean_box(0);
v_isShared_1439_ = v_isSharedCheck_1443_;
goto v_resetjp_1437_;
}
v_resetjp_1437_:
{
lean_object* v___x_1441_; 
if (v_isShared_1439_ == 0)
{
v___x_1441_ = v___x_1438_;
goto v_reusejp_1440_;
}
else
{
lean_object* v_reuseFailAlloc_1442_; 
v_reuseFailAlloc_1442_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1442_, 0, v_a_1436_);
v___x_1441_ = v_reuseFailAlloc_1442_;
goto v_reusejp_1440_;
}
v_reusejp_1440_:
{
return v___x_1441_;
}
}
}
else
{
lean_object* v_a_1444_; lean_object* v___x_1446_; uint8_t v_isShared_1447_; uint8_t v_isSharedCheck_1462_; 
v_a_1444_ = lean_ctor_get(v___x_1435_, 0);
v_isSharedCheck_1462_ = !lean_is_exclusive(v___x_1435_);
if (v_isSharedCheck_1462_ == 0)
{
v___x_1446_ = v___x_1435_;
v_isShared_1447_ = v_isSharedCheck_1462_;
goto v_resetjp_1445_;
}
else
{
lean_inc(v_a_1444_);
lean_dec(v___x_1435_);
v___x_1446_ = lean_box(0);
v_isShared_1447_ = v_isSharedCheck_1462_;
goto v_resetjp_1445_;
}
v_resetjp_1445_:
{
lean_object* v_fst_1448_; lean_object* v_snd_1449_; lean_object* v___x_1451_; uint8_t v_isShared_1452_; uint8_t v_isSharedCheck_1461_; 
v_fst_1448_ = lean_ctor_get(v_a_1444_, 0);
v_snd_1449_ = lean_ctor_get(v_a_1444_, 1);
v_isSharedCheck_1461_ = !lean_is_exclusive(v_a_1444_);
if (v_isSharedCheck_1461_ == 0)
{
v___x_1451_ = v_a_1444_;
v_isShared_1452_ = v_isSharedCheck_1461_;
goto v_resetjp_1450_;
}
else
{
lean_inc(v_snd_1449_);
lean_inc(v_fst_1448_);
lean_dec(v_a_1444_);
v___x_1451_ = lean_box(0);
v_isShared_1452_ = v_isSharedCheck_1461_;
goto v_resetjp_1450_;
}
v_resetjp_1450_:
{
lean_object* v___f_1453_; lean_object* v___x_1454_; lean_object* v___x_1456_; 
v___f_1453_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__3___boxed), 3, 1);
lean_closure_set(v___f_1453_, 0, v_fst_1448_);
v___x_1454_ = lp_TensorEngine_PrimCheck_flatten(v_fst_1421_, v_fst_1433_, v___f_1453_);
if (v_isShared_1452_ == 0)
{
lean_ctor_set(v___x_1451_, 0, v___x_1454_);
v___x_1456_ = v___x_1451_;
goto v_reusejp_1455_;
}
else
{
lean_object* v_reuseFailAlloc_1460_; 
v_reuseFailAlloc_1460_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1460_, 0, v___x_1454_);
lean_ctor_set(v_reuseFailAlloc_1460_, 1, v_snd_1449_);
v___x_1456_ = v_reuseFailAlloc_1460_;
goto v_reusejp_1455_;
}
v_reusejp_1455_:
{
lean_object* v___x_1458_; 
if (v_isShared_1447_ == 0)
{
lean_ctor_set(v___x_1446_, 0, v___x_1456_);
v___x_1458_ = v___x_1446_;
goto v_reusejp_1457_;
}
else
{
lean_object* v_reuseFailAlloc_1459_; 
v_reuseFailAlloc_1459_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1459_, 0, v___x_1456_);
v___x_1458_ = v_reuseFailAlloc_1459_;
goto v_reusejp_1457_;
}
v_reusejp_1457_:
{
return v___x_1458_;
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
lean_object* v___x_1463_; 
v___x_1463_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1463_) == 0)
{
lean_object* v_a_1464_; lean_object* v___x_1466_; uint8_t v_isShared_1467_; uint8_t v_isSharedCheck_1471_; 
v_a_1464_ = lean_ctor_get(v___x_1463_, 0);
v_isSharedCheck_1471_ = !lean_is_exclusive(v___x_1463_);
if (v_isSharedCheck_1471_ == 0)
{
v___x_1466_ = v___x_1463_;
v_isShared_1467_ = v_isSharedCheck_1471_;
goto v_resetjp_1465_;
}
else
{
lean_inc(v_a_1464_);
lean_dec(v___x_1463_);
v___x_1466_ = lean_box(0);
v_isShared_1467_ = v_isSharedCheck_1471_;
goto v_resetjp_1465_;
}
v_resetjp_1465_:
{
lean_object* v___x_1469_; 
if (v_isShared_1467_ == 0)
{
v___x_1469_ = v___x_1466_;
goto v_reusejp_1468_;
}
else
{
lean_object* v_reuseFailAlloc_1470_; 
v_reuseFailAlloc_1470_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1470_, 0, v_a_1464_);
v___x_1469_ = v_reuseFailAlloc_1470_;
goto v_reusejp_1468_;
}
v_reusejp_1468_:
{
return v___x_1469_;
}
}
}
else
{
lean_object* v_a_1472_; lean_object* v_fst_1473_; lean_object* v_snd_1474_; lean_object* v___x_1475_; 
v_a_1472_ = lean_ctor_get(v___x_1463_, 0);
lean_inc(v_a_1472_);
lean_dec_ref_known(v___x_1463_, 1);
v_fst_1473_ = lean_ctor_get(v_a_1472_, 0);
lean_inc(v_fst_1473_);
v_snd_1474_ = lean_ctor_get(v_a_1472_, 1);
lean_inc(v_snd_1474_);
lean_dec(v_a_1472_);
v___x_1475_ = lp_TensorEngine_PrimCheck_nat(v_snd_1474_);
if (lean_obj_tag(v___x_1475_) == 0)
{
lean_object* v_a_1476_; lean_object* v___x_1478_; uint8_t v_isShared_1479_; uint8_t v_isSharedCheck_1483_; 
lean_dec(v_fst_1473_);
v_a_1476_ = lean_ctor_get(v___x_1475_, 0);
v_isSharedCheck_1483_ = !lean_is_exclusive(v___x_1475_);
if (v_isSharedCheck_1483_ == 0)
{
v___x_1478_ = v___x_1475_;
v_isShared_1479_ = v_isSharedCheck_1483_;
goto v_resetjp_1477_;
}
else
{
lean_inc(v_a_1476_);
lean_dec(v___x_1475_);
v___x_1478_ = lean_box(0);
v_isShared_1479_ = v_isSharedCheck_1483_;
goto v_resetjp_1477_;
}
v_resetjp_1477_:
{
lean_object* v___x_1481_; 
if (v_isShared_1479_ == 0)
{
v___x_1481_ = v___x_1478_;
goto v_reusejp_1480_;
}
else
{
lean_object* v_reuseFailAlloc_1482_; 
v_reuseFailAlloc_1482_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1482_, 0, v_a_1476_);
v___x_1481_ = v_reuseFailAlloc_1482_;
goto v_reusejp_1480_;
}
v_reusejp_1480_:
{
return v___x_1481_;
}
}
}
else
{
lean_object* v_a_1484_; lean_object* v_fst_1485_; lean_object* v_snd_1486_; lean_object* v___x_1487_; 
v_a_1484_ = lean_ctor_get(v___x_1475_, 0);
lean_inc(v_a_1484_);
lean_dec_ref_known(v___x_1475_, 1);
v_fst_1485_ = lean_ctor_get(v_a_1484_, 0);
lean_inc(v_fst_1485_);
v_snd_1486_ = lean_ctor_get(v_a_1484_, 1);
lean_inc(v_snd_1486_);
lean_dec(v_a_1484_);
lean_inc(v_fst_1473_);
v___x_1487_ = lp_TensorEngine_PrimCheck_vector(v_fst_1473_, v_snd_1486_);
if (lean_obj_tag(v___x_1487_) == 0)
{
lean_object* v_a_1488_; lean_object* v___x_1490_; uint8_t v_isShared_1491_; uint8_t v_isSharedCheck_1495_; 
lean_dec(v_fst_1485_);
lean_dec(v_fst_1473_);
v_a_1488_ = lean_ctor_get(v___x_1487_, 0);
v_isSharedCheck_1495_ = !lean_is_exclusive(v___x_1487_);
if (v_isSharedCheck_1495_ == 0)
{
v___x_1490_ = v___x_1487_;
v_isShared_1491_ = v_isSharedCheck_1495_;
goto v_resetjp_1489_;
}
else
{
lean_inc(v_a_1488_);
lean_dec(v___x_1487_);
v___x_1490_ = lean_box(0);
v_isShared_1491_ = v_isSharedCheck_1495_;
goto v_resetjp_1489_;
}
v_resetjp_1489_:
{
lean_object* v___x_1493_; 
if (v_isShared_1491_ == 0)
{
v___x_1493_ = v___x_1490_;
goto v_reusejp_1492_;
}
else
{
lean_object* v_reuseFailAlloc_1494_; 
v_reuseFailAlloc_1494_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1494_, 0, v_a_1488_);
v___x_1493_ = v_reuseFailAlloc_1494_;
goto v_reusejp_1492_;
}
v_reusejp_1492_:
{
return v___x_1493_;
}
}
}
else
{
lean_object* v_a_1496_; lean_object* v_fst_1497_; lean_object* v_snd_1498_; lean_object* v___x_1499_; 
v_a_1496_ = lean_ctor_get(v___x_1487_, 0);
lean_inc(v_a_1496_);
lean_dec_ref_known(v___x_1487_, 1);
v_fst_1497_ = lean_ctor_get(v_a_1496_, 0);
lean_inc(v_fst_1497_);
v_snd_1498_ = lean_ctor_get(v_a_1496_, 1);
lean_inc(v_snd_1498_);
lean_dec(v_a_1496_);
lean_inc(v_fst_1485_);
v___x_1499_ = lp_TensorEngine_PrimCheck_vector(v_fst_1485_, v_snd_1498_);
if (lean_obj_tag(v___x_1499_) == 0)
{
lean_object* v_a_1500_; lean_object* v___x_1502_; uint8_t v_isShared_1503_; uint8_t v_isSharedCheck_1507_; 
lean_dec(v_fst_1497_);
lean_dec(v_fst_1485_);
lean_dec(v_fst_1473_);
v_a_1500_ = lean_ctor_get(v___x_1499_, 0);
v_isSharedCheck_1507_ = !lean_is_exclusive(v___x_1499_);
if (v_isSharedCheck_1507_ == 0)
{
v___x_1502_ = v___x_1499_;
v_isShared_1503_ = v_isSharedCheck_1507_;
goto v_resetjp_1501_;
}
else
{
lean_inc(v_a_1500_);
lean_dec(v___x_1499_);
v___x_1502_ = lean_box(0);
v_isShared_1503_ = v_isSharedCheck_1507_;
goto v_resetjp_1501_;
}
v_resetjp_1501_:
{
lean_object* v___x_1505_; 
if (v_isShared_1503_ == 0)
{
v___x_1505_ = v___x_1502_;
goto v_reusejp_1504_;
}
else
{
lean_object* v_reuseFailAlloc_1506_; 
v_reuseFailAlloc_1506_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1506_, 0, v_a_1500_);
v___x_1505_ = v_reuseFailAlloc_1506_;
goto v_reusejp_1504_;
}
v_reusejp_1504_:
{
return v___x_1505_;
}
}
}
else
{
lean_object* v_a_1508_; lean_object* v___x_1510_; uint8_t v_isShared_1511_; uint8_t v_isSharedCheck_1527_; 
v_a_1508_ = lean_ctor_get(v___x_1499_, 0);
v_isSharedCheck_1527_ = !lean_is_exclusive(v___x_1499_);
if (v_isSharedCheck_1527_ == 0)
{
v___x_1510_ = v___x_1499_;
v_isShared_1511_ = v_isSharedCheck_1527_;
goto v_resetjp_1509_;
}
else
{
lean_inc(v_a_1508_);
lean_dec(v___x_1499_);
v___x_1510_ = lean_box(0);
v_isShared_1511_ = v_isSharedCheck_1527_;
goto v_resetjp_1509_;
}
v_resetjp_1509_:
{
lean_object* v_fst_1512_; lean_object* v_snd_1513_; lean_object* v___x_1515_; uint8_t v_isShared_1516_; uint8_t v_isSharedCheck_1526_; 
v_fst_1512_ = lean_ctor_get(v_a_1508_, 0);
v_snd_1513_ = lean_ctor_get(v_a_1508_, 1);
v_isSharedCheck_1526_ = !lean_is_exclusive(v_a_1508_);
if (v_isSharedCheck_1526_ == 0)
{
v___x_1515_ = v_a_1508_;
v_isShared_1516_ = v_isSharedCheck_1526_;
goto v_resetjp_1514_;
}
else
{
lean_inc(v_snd_1513_);
lean_inc(v_fst_1512_);
lean_dec(v_a_1508_);
v___x_1515_ = lean_box(0);
v_isShared_1516_ = v_isSharedCheck_1526_;
goto v_resetjp_1514_;
}
v_resetjp_1514_:
{
lean_object* v___f_1517_; lean_object* v___x_1518_; lean_object* v___x_1519_; lean_object* v___x_1521_; 
lean_inc(v_fst_1473_);
v___f_1517_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__4___boxed), 4, 3);
lean_closure_set(v___f_1517_, 0, v_fst_1473_);
lean_closure_set(v___f_1517_, 1, v_fst_1497_);
lean_closure_set(v___f_1517_, 2, v_fst_1512_);
v___x_1518_ = lean_nat_add(v_fst_1473_, v_fst_1485_);
lean_dec(v_fst_1485_);
lean_dec(v_fst_1473_);
v___x_1519_ = lp_TensorEngine_PrimCheck_values(v___x_1518_, v___f_1517_);
if (v_isShared_1516_ == 0)
{
lean_ctor_set(v___x_1515_, 0, v___x_1519_);
v___x_1521_ = v___x_1515_;
goto v_reusejp_1520_;
}
else
{
lean_object* v_reuseFailAlloc_1525_; 
v_reuseFailAlloc_1525_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1525_, 0, v___x_1519_);
lean_ctor_set(v_reuseFailAlloc_1525_, 1, v_snd_1513_);
v___x_1521_ = v_reuseFailAlloc_1525_;
goto v_reusejp_1520_;
}
v_reusejp_1520_:
{
lean_object* v___x_1523_; 
if (v_isShared_1511_ == 0)
{
lean_ctor_set(v___x_1510_, 0, v___x_1521_);
v___x_1523_ = v___x_1510_;
goto v_reusejp_1522_;
}
else
{
lean_object* v_reuseFailAlloc_1524_; 
v_reuseFailAlloc_1524_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1524_, 0, v___x_1521_);
v___x_1523_ = v_reuseFailAlloc_1524_;
goto v_reusejp_1522_;
}
v_reusejp_1522_:
{
return v___x_1523_;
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
lean_object* v___x_1528_; 
v___x_1528_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1528_) == 0)
{
lean_object* v_a_1529_; lean_object* v___x_1531_; uint8_t v_isShared_1532_; uint8_t v_isSharedCheck_1536_; 
v_a_1529_ = lean_ctor_get(v___x_1528_, 0);
v_isSharedCheck_1536_ = !lean_is_exclusive(v___x_1528_);
if (v_isSharedCheck_1536_ == 0)
{
v___x_1531_ = v___x_1528_;
v_isShared_1532_ = v_isSharedCheck_1536_;
goto v_resetjp_1530_;
}
else
{
lean_inc(v_a_1529_);
lean_dec(v___x_1528_);
v___x_1531_ = lean_box(0);
v_isShared_1532_ = v_isSharedCheck_1536_;
goto v_resetjp_1530_;
}
v_resetjp_1530_:
{
lean_object* v___x_1534_; 
if (v_isShared_1532_ == 0)
{
v___x_1534_ = v___x_1531_;
goto v_reusejp_1533_;
}
else
{
lean_object* v_reuseFailAlloc_1535_; 
v_reuseFailAlloc_1535_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1535_, 0, v_a_1529_);
v___x_1534_ = v_reuseFailAlloc_1535_;
goto v_reusejp_1533_;
}
v_reusejp_1533_:
{
return v___x_1534_;
}
}
}
else
{
lean_object* v_a_1537_; lean_object* v_fst_1538_; lean_object* v_snd_1539_; lean_object* v___x_1540_; 
v_a_1537_ = lean_ctor_get(v___x_1528_, 0);
lean_inc(v_a_1537_);
lean_dec_ref_known(v___x_1528_, 1);
v_fst_1538_ = lean_ctor_get(v_a_1537_, 0);
lean_inc(v_fst_1538_);
v_snd_1539_ = lean_ctor_get(v_a_1537_, 1);
lean_inc(v_snd_1539_);
lean_dec(v_a_1537_);
v___x_1540_ = lp_TensorEngine_PrimCheck_nat(v_snd_1539_);
if (lean_obj_tag(v___x_1540_) == 0)
{
lean_object* v_a_1541_; lean_object* v___x_1543_; uint8_t v_isShared_1544_; uint8_t v_isSharedCheck_1548_; 
lean_dec(v_fst_1538_);
v_a_1541_ = lean_ctor_get(v___x_1540_, 0);
v_isSharedCheck_1548_ = !lean_is_exclusive(v___x_1540_);
if (v_isSharedCheck_1548_ == 0)
{
v___x_1543_ = v___x_1540_;
v_isShared_1544_ = v_isSharedCheck_1548_;
goto v_resetjp_1542_;
}
else
{
lean_inc(v_a_1541_);
lean_dec(v___x_1540_);
v___x_1543_ = lean_box(0);
v_isShared_1544_ = v_isSharedCheck_1548_;
goto v_resetjp_1542_;
}
v_resetjp_1542_:
{
lean_object* v___x_1546_; 
if (v_isShared_1544_ == 0)
{
v___x_1546_ = v___x_1543_;
goto v_reusejp_1545_;
}
else
{
lean_object* v_reuseFailAlloc_1547_; 
v_reuseFailAlloc_1547_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1547_, 0, v_a_1541_);
v___x_1546_ = v_reuseFailAlloc_1547_;
goto v_reusejp_1545_;
}
v_reusejp_1545_:
{
return v___x_1546_;
}
}
}
else
{
lean_object* v_a_1549_; lean_object* v_fst_1550_; lean_object* v_snd_1551_; lean_object* v___x_1552_; lean_object* v___x_1553_; lean_object* v___x_1554_; lean_object* v___x_1555_; uint8_t v___x_1556_; lean_object* v___x_1557_; 
v_a_1549_ = lean_ctor_get(v___x_1540_, 0);
lean_inc(v_a_1549_);
lean_dec_ref_known(v___x_1540_, 1);
v_fst_1550_ = lean_ctor_get(v_a_1549_, 0);
lean_inc_n(v_fst_1550_, 2);
v_snd_1551_ = lean_ctor_get(v_a_1549_, 1);
lean_inc(v_snd_1551_);
lean_dec(v_a_1549_);
v___x_1552_ = lean_unsigned_to_nat(0u);
v___x_1553_ = ((lean_object*)(lp_TensorEngine_run___closed__20));
v___x_1554_ = lean_unsigned_to_nat(1u);
v___x_1555_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1555_, 0, v___x_1552_);
lean_ctor_set(v___x_1555_, 1, v_fst_1550_);
lean_ctor_set(v___x_1555_, 2, v___x_1554_);
v___x_1556_ = lean_nat_dec_lt(v___x_1552_, v_fst_1538_);
v___x_1557_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg(v___x_1555_, v___x_1553_, v___x_1552_, v_snd_1551_);
lean_dec_ref_known(v___x_1555_, 3);
if (lean_obj_tag(v___x_1557_) == 0)
{
lean_object* v_a_1558_; lean_object* v___x_1560_; uint8_t v_isShared_1561_; uint8_t v_isSharedCheck_1565_; 
lean_dec(v_fst_1550_);
lean_dec(v_fst_1538_);
v_a_1558_ = lean_ctor_get(v___x_1557_, 0);
v_isSharedCheck_1565_ = !lean_is_exclusive(v___x_1557_);
if (v_isSharedCheck_1565_ == 0)
{
v___x_1560_ = v___x_1557_;
v_isShared_1561_ = v_isSharedCheck_1565_;
goto v_resetjp_1559_;
}
else
{
lean_inc(v_a_1558_);
lean_dec(v___x_1557_);
v___x_1560_ = lean_box(0);
v_isShared_1561_ = v_isSharedCheck_1565_;
goto v_resetjp_1559_;
}
v_resetjp_1559_:
{
lean_object* v___x_1563_; 
if (v_isShared_1561_ == 0)
{
v___x_1563_ = v___x_1560_;
goto v_reusejp_1562_;
}
else
{
lean_object* v_reuseFailAlloc_1564_; 
v_reuseFailAlloc_1564_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1564_, 0, v_a_1558_);
v___x_1563_ = v_reuseFailAlloc_1564_;
goto v_reusejp_1562_;
}
v_reusejp_1562_:
{
return v___x_1563_;
}
}
}
else
{
lean_object* v_a_1566_; lean_object* v_fst_1567_; lean_object* v_snd_1568_; lean_object* v___x_1569_; 
v_a_1566_ = lean_ctor_get(v___x_1557_, 0);
lean_inc(v_a_1566_);
lean_dec_ref_known(v___x_1557_, 1);
v_fst_1567_ = lean_ctor_get(v_a_1566_, 0);
lean_inc(v_fst_1567_);
v_snd_1568_ = lean_ctor_get(v_a_1566_, 1);
lean_inc(v_snd_1568_);
lean_dec(v_a_1566_);
lean_inc(v_fst_1538_);
v___x_1569_ = lp_TensorEngine_PrimCheck_vector(v_fst_1538_, v_snd_1568_);
if (lean_obj_tag(v___x_1569_) == 0)
{
lean_object* v_a_1570_; lean_object* v___x_1572_; uint8_t v_isShared_1573_; uint8_t v_isSharedCheck_1577_; 
lean_dec(v_fst_1567_);
lean_dec(v_fst_1550_);
lean_dec(v_fst_1538_);
v_a_1570_ = lean_ctor_get(v___x_1569_, 0);
v_isSharedCheck_1577_ = !lean_is_exclusive(v___x_1569_);
if (v_isSharedCheck_1577_ == 0)
{
v___x_1572_ = v___x_1569_;
v_isShared_1573_ = v_isSharedCheck_1577_;
goto v_resetjp_1571_;
}
else
{
lean_inc(v_a_1570_);
lean_dec(v___x_1569_);
v___x_1572_ = lean_box(0);
v_isShared_1573_ = v_isSharedCheck_1577_;
goto v_resetjp_1571_;
}
v_resetjp_1571_:
{
lean_object* v___x_1575_; 
if (v_isShared_1573_ == 0)
{
v___x_1575_ = v___x_1572_;
goto v_reusejp_1574_;
}
else
{
lean_object* v_reuseFailAlloc_1576_; 
v_reuseFailAlloc_1576_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1576_, 0, v_a_1570_);
v___x_1575_ = v_reuseFailAlloc_1576_;
goto v_reusejp_1574_;
}
v_reusejp_1574_:
{
return v___x_1575_;
}
}
}
else
{
lean_object* v_a_1578_; lean_object* v___x_1580_; uint8_t v_isShared_1581_; uint8_t v_isSharedCheck_1598_; 
v_a_1578_ = lean_ctor_get(v___x_1569_, 0);
v_isSharedCheck_1598_ = !lean_is_exclusive(v___x_1569_);
if (v_isSharedCheck_1598_ == 0)
{
v___x_1580_ = v___x_1569_;
v_isShared_1581_ = v_isSharedCheck_1598_;
goto v_resetjp_1579_;
}
else
{
lean_inc(v_a_1578_);
lean_dec(v___x_1569_);
v___x_1580_ = lean_box(0);
v_isShared_1581_ = v_isSharedCheck_1598_;
goto v_resetjp_1579_;
}
v_resetjp_1579_:
{
if (v___x_1556_ == 0)
{
lean_object* v___x_1582_; 
lean_del_object(v___x_1580_);
lean_dec(v_a_1578_);
lean_dec(v_fst_1567_);
lean_dec(v_fst_1550_);
lean_dec(v_fst_1538_);
v___x_1582_ = ((lean_object*)(lp_TensorEngine_run___closed__22));
return v___x_1582_;
}
else
{
lean_object* v_fst_1583_; lean_object* v_snd_1584_; lean_object* v___x_1586_; uint8_t v_isShared_1587_; uint8_t v_isSharedCheck_1597_; 
v_fst_1583_ = lean_ctor_get(v_a_1578_, 0);
v_snd_1584_ = lean_ctor_get(v_a_1578_, 1);
v_isSharedCheck_1597_ = !lean_is_exclusive(v_a_1578_);
if (v_isSharedCheck_1597_ == 0)
{
v___x_1586_ = v_a_1578_;
v_isShared_1587_ = v_isSharedCheck_1597_;
goto v_resetjp_1585_;
}
else
{
lean_inc(v_snd_1584_);
lean_inc(v_fst_1583_);
lean_dec(v_a_1578_);
v___x_1586_ = lean_box(0);
v_isShared_1587_ = v_isSharedCheck_1597_;
goto v_resetjp_1585_;
}
v_resetjp_1585_:
{
lean_object* v___f_1588_; lean_object* v___x_1589_; lean_object* v___x_1590_; lean_object* v___x_1592_; 
lean_inc(v_fst_1538_);
v___f_1588_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__5___boxed), 4, 3);
lean_closure_set(v___f_1588_, 0, v_fst_1567_);
lean_closure_set(v___f_1588_, 1, v___x_1552_);
lean_closure_set(v___f_1588_, 2, v_fst_1538_);
lean_inc(v_fst_1550_);
v___x_1589_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_reindex___boxed), 6, 5);
lean_closure_set(v___x_1589_, 0, lean_box(0));
lean_closure_set(v___x_1589_, 1, v_fst_1550_);
lean_closure_set(v___x_1589_, 2, v_fst_1538_);
lean_closure_set(v___x_1589_, 3, v___f_1588_);
lean_closure_set(v___x_1589_, 4, v_fst_1583_);
v___x_1590_ = lp_TensorEngine_PrimCheck_values(v_fst_1550_, v___x_1589_);
if (v_isShared_1587_ == 0)
{
lean_ctor_set(v___x_1586_, 0, v___x_1590_);
v___x_1592_ = v___x_1586_;
goto v_reusejp_1591_;
}
else
{
lean_object* v_reuseFailAlloc_1596_; 
v_reuseFailAlloc_1596_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1596_, 0, v___x_1590_);
lean_ctor_set(v_reuseFailAlloc_1596_, 1, v_snd_1584_);
v___x_1592_ = v_reuseFailAlloc_1596_;
goto v_reusejp_1591_;
}
v_reusejp_1591_:
{
lean_object* v___x_1594_; 
if (v_isShared_1581_ == 0)
{
lean_ctor_set(v___x_1580_, 0, v___x_1592_);
v___x_1594_ = v___x_1580_;
goto v_reusejp_1593_;
}
else
{
lean_object* v_reuseFailAlloc_1595_; 
v_reuseFailAlloc_1595_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1595_, 0, v___x_1592_);
v___x_1594_ = v_reuseFailAlloc_1595_;
goto v_reusejp_1593_;
}
v_reusejp_1593_:
{
return v___x_1594_;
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
lean_object* v___x_1599_; 
v___x_1599_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1599_) == 0)
{
lean_object* v_a_1600_; lean_object* v___x_1602_; uint8_t v_isShared_1603_; uint8_t v_isSharedCheck_1607_; 
v_a_1600_ = lean_ctor_get(v___x_1599_, 0);
v_isSharedCheck_1607_ = !lean_is_exclusive(v___x_1599_);
if (v_isSharedCheck_1607_ == 0)
{
v___x_1602_ = v___x_1599_;
v_isShared_1603_ = v_isSharedCheck_1607_;
goto v_resetjp_1601_;
}
else
{
lean_inc(v_a_1600_);
lean_dec(v___x_1599_);
v___x_1602_ = lean_box(0);
v_isShared_1603_ = v_isSharedCheck_1607_;
goto v_resetjp_1601_;
}
v_resetjp_1601_:
{
lean_object* v___x_1605_; 
if (v_isShared_1603_ == 0)
{
v___x_1605_ = v___x_1602_;
goto v_reusejp_1604_;
}
else
{
lean_object* v_reuseFailAlloc_1606_; 
v_reuseFailAlloc_1606_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1606_, 0, v_a_1600_);
v___x_1605_ = v_reuseFailAlloc_1606_;
goto v_reusejp_1604_;
}
v_reusejp_1604_:
{
return v___x_1605_;
}
}
}
else
{
lean_object* v_a_1608_; lean_object* v_fst_1609_; lean_object* v_snd_1610_; lean_object* v___x_1611_; 
v_a_1608_ = lean_ctor_get(v___x_1599_, 0);
lean_inc(v_a_1608_);
lean_dec_ref_known(v___x_1599_, 1);
v_fst_1609_ = lean_ctor_get(v_a_1608_, 0);
lean_inc_n(v_fst_1609_, 2);
v_snd_1610_ = lean_ctor_get(v_a_1608_, 1);
lean_inc(v_snd_1610_);
lean_dec(v_a_1608_);
v___x_1611_ = lp_TensorEngine_PrimCheck_vector(v_fst_1609_, v_snd_1610_);
if (lean_obj_tag(v___x_1611_) == 0)
{
lean_object* v_a_1612_; lean_object* v___x_1614_; uint8_t v_isShared_1615_; uint8_t v_isSharedCheck_1619_; 
lean_dec(v_fst_1609_);
v_a_1612_ = lean_ctor_get(v___x_1611_, 0);
v_isSharedCheck_1619_ = !lean_is_exclusive(v___x_1611_);
if (v_isSharedCheck_1619_ == 0)
{
v___x_1614_ = v___x_1611_;
v_isShared_1615_ = v_isSharedCheck_1619_;
goto v_resetjp_1613_;
}
else
{
lean_inc(v_a_1612_);
lean_dec(v___x_1611_);
v___x_1614_ = lean_box(0);
v_isShared_1615_ = v_isSharedCheck_1619_;
goto v_resetjp_1613_;
}
v_resetjp_1613_:
{
lean_object* v___x_1617_; 
if (v_isShared_1615_ == 0)
{
v___x_1617_ = v___x_1614_;
goto v_reusejp_1616_;
}
else
{
lean_object* v_reuseFailAlloc_1618_; 
v_reuseFailAlloc_1618_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1618_, 0, v_a_1612_);
v___x_1617_ = v_reuseFailAlloc_1618_;
goto v_reusejp_1616_;
}
v_reusejp_1616_:
{
return v___x_1617_;
}
}
}
else
{
lean_object* v_a_1620_; lean_object* v_fst_1621_; lean_object* v_snd_1622_; lean_object* v___x_1623_; 
v_a_1620_ = lean_ctor_get(v___x_1611_, 0);
lean_inc(v_a_1620_);
lean_dec_ref_known(v___x_1611_, 1);
v_fst_1621_ = lean_ctor_get(v_a_1620_, 0);
lean_inc(v_fst_1621_);
v_snd_1622_ = lean_ctor_get(v_a_1620_, 1);
lean_inc(v_snd_1622_);
lean_dec(v_a_1620_);
lean_inc(v_fst_1609_);
v___x_1623_ = lp_TensorEngine_PrimCheck_vector(v_fst_1609_, v_snd_1622_);
if (lean_obj_tag(v___x_1623_) == 0)
{
lean_object* v_a_1624_; lean_object* v___x_1626_; uint8_t v_isShared_1627_; uint8_t v_isSharedCheck_1631_; 
lean_dec(v_fst_1621_);
lean_dec(v_fst_1609_);
v_a_1624_ = lean_ctor_get(v___x_1623_, 0);
v_isSharedCheck_1631_ = !lean_is_exclusive(v___x_1623_);
if (v_isSharedCheck_1631_ == 0)
{
v___x_1626_ = v___x_1623_;
v_isShared_1627_ = v_isSharedCheck_1631_;
goto v_resetjp_1625_;
}
else
{
lean_inc(v_a_1624_);
lean_dec(v___x_1623_);
v___x_1626_ = lean_box(0);
v_isShared_1627_ = v_isSharedCheck_1631_;
goto v_resetjp_1625_;
}
v_resetjp_1625_:
{
lean_object* v___x_1629_; 
if (v_isShared_1627_ == 0)
{
v___x_1629_ = v___x_1626_;
goto v_reusejp_1628_;
}
else
{
lean_object* v_reuseFailAlloc_1630_; 
v_reuseFailAlloc_1630_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1630_, 0, v_a_1624_);
v___x_1629_ = v_reuseFailAlloc_1630_;
goto v_reusejp_1628_;
}
v_reusejp_1628_:
{
return v___x_1629_;
}
}
}
else
{
lean_object* v_a_1632_; lean_object* v_fst_1633_; lean_object* v_snd_1634_; lean_object* v___x_1635_; 
v_a_1632_ = lean_ctor_get(v___x_1623_, 0);
lean_inc(v_a_1632_);
lean_dec_ref_known(v___x_1623_, 1);
v_fst_1633_ = lean_ctor_get(v_a_1632_, 0);
lean_inc(v_fst_1633_);
v_snd_1634_ = lean_ctor_get(v_a_1632_, 1);
lean_inc(v_snd_1634_);
lean_dec(v_a_1632_);
lean_inc(v_fst_1609_);
v___x_1635_ = lp_TensorEngine_PrimCheck_vector(v_fst_1609_, v_snd_1634_);
if (lean_obj_tag(v___x_1635_) == 0)
{
lean_object* v_a_1636_; lean_object* v___x_1638_; uint8_t v_isShared_1639_; uint8_t v_isSharedCheck_1643_; 
lean_dec(v_fst_1633_);
lean_dec(v_fst_1621_);
lean_dec(v_fst_1609_);
v_a_1636_ = lean_ctor_get(v___x_1635_, 0);
v_isSharedCheck_1643_ = !lean_is_exclusive(v___x_1635_);
if (v_isSharedCheck_1643_ == 0)
{
v___x_1638_ = v___x_1635_;
v_isShared_1639_ = v_isSharedCheck_1643_;
goto v_resetjp_1637_;
}
else
{
lean_inc(v_a_1636_);
lean_dec(v___x_1635_);
v___x_1638_ = lean_box(0);
v_isShared_1639_ = v_isSharedCheck_1643_;
goto v_resetjp_1637_;
}
v_resetjp_1637_:
{
lean_object* v___x_1641_; 
if (v_isShared_1639_ == 0)
{
v___x_1641_ = v___x_1638_;
goto v_reusejp_1640_;
}
else
{
lean_object* v_reuseFailAlloc_1642_; 
v_reuseFailAlloc_1642_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1642_, 0, v_a_1636_);
v___x_1641_ = v_reuseFailAlloc_1642_;
goto v_reusejp_1640_;
}
v_reusejp_1640_:
{
return v___x_1641_;
}
}
}
else
{
lean_object* v_a_1644_; lean_object* v_fst_1645_; lean_object* v_snd_1646_; lean_object* v___x_1647_; 
v_a_1644_ = lean_ctor_get(v___x_1635_, 0);
lean_inc(v_a_1644_);
lean_dec_ref_known(v___x_1635_, 1);
v_fst_1645_ = lean_ctor_get(v_a_1644_, 0);
lean_inc(v_fst_1645_);
v_snd_1646_ = lean_ctor_get(v_a_1644_, 1);
lean_inc(v_snd_1646_);
lean_dec(v_a_1644_);
lean_inc(v_fst_1609_);
v___x_1647_ = lp_TensorEngine_PrimCheck_vector(v_fst_1609_, v_snd_1646_);
if (lean_obj_tag(v___x_1647_) == 0)
{
lean_object* v_a_1648_; lean_object* v___x_1650_; uint8_t v_isShared_1651_; uint8_t v_isSharedCheck_1655_; 
lean_dec(v_fst_1645_);
lean_dec(v_fst_1633_);
lean_dec(v_fst_1621_);
lean_dec(v_fst_1609_);
v_a_1648_ = lean_ctor_get(v___x_1647_, 0);
v_isSharedCheck_1655_ = !lean_is_exclusive(v___x_1647_);
if (v_isSharedCheck_1655_ == 0)
{
v___x_1650_ = v___x_1647_;
v_isShared_1651_ = v_isSharedCheck_1655_;
goto v_resetjp_1649_;
}
else
{
lean_inc(v_a_1648_);
lean_dec(v___x_1647_);
v___x_1650_ = lean_box(0);
v_isShared_1651_ = v_isSharedCheck_1655_;
goto v_resetjp_1649_;
}
v_resetjp_1649_:
{
lean_object* v___x_1653_; 
if (v_isShared_1651_ == 0)
{
v___x_1653_ = v___x_1650_;
goto v_reusejp_1652_;
}
else
{
lean_object* v_reuseFailAlloc_1654_; 
v_reuseFailAlloc_1654_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1654_, 0, v_a_1648_);
v___x_1653_ = v_reuseFailAlloc_1654_;
goto v_reusejp_1652_;
}
v_reusejp_1652_:
{
return v___x_1653_;
}
}
}
else
{
lean_object* v_a_1656_; lean_object* v___x_1658_; uint8_t v_isShared_1659_; uint8_t v_isSharedCheck_1680_; 
v_a_1656_ = lean_ctor_get(v___x_1647_, 0);
v_isSharedCheck_1680_ = !lean_is_exclusive(v___x_1647_);
if (v_isSharedCheck_1680_ == 0)
{
v___x_1658_ = v___x_1647_;
v_isShared_1659_ = v_isSharedCheck_1680_;
goto v_resetjp_1657_;
}
else
{
lean_inc(v_a_1656_);
lean_dec(v___x_1647_);
v___x_1658_ = lean_box(0);
v_isShared_1659_ = v_isSharedCheck_1680_;
goto v_resetjp_1657_;
}
v_resetjp_1657_:
{
lean_object* v_fst_1660_; lean_object* v_snd_1661_; lean_object* v___x_1663_; uint8_t v_isShared_1664_; uint8_t v_isSharedCheck_1679_; 
v_fst_1660_ = lean_ctor_get(v_a_1656_, 0);
v_snd_1661_ = lean_ctor_get(v_a_1656_, 1);
v_isSharedCheck_1679_ = !lean_is_exclusive(v_a_1656_);
if (v_isSharedCheck_1679_ == 0)
{
v___x_1663_ = v_a_1656_;
v_isShared_1664_ = v_isSharedCheck_1679_;
goto v_resetjp_1662_;
}
else
{
lean_inc(v_snd_1661_);
lean_inc(v_fst_1660_);
lean_dec(v_a_1656_);
v___x_1663_ = lean_box(0);
v_isShared_1664_ = v_isSharedCheck_1679_;
goto v_resetjp_1662_;
}
v_resetjp_1662_:
{
lean_object* v___f_1665_; lean_object* v___f_1666_; lean_object* v___f_1667_; lean_object* v___x_1668_; lean_object* v___x_1669_; lean_object* v___x_1670_; lean_object* v___x_1671_; lean_object* v___x_1672_; lean_object* v___x_1674_; 
lean_inc_n(v_fst_1621_, 2);
v___f_1665_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__6___boxed), 4, 3);
lean_closure_set(v___f_1665_, 0, v_fst_1621_);
lean_closure_set(v___f_1665_, 1, v_fst_1633_);
lean_closure_set(v___f_1665_, 2, v_fst_1645_);
lean_inc(v_fst_1660_);
v___f_1666_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__7___boxed), 3, 2);
lean_closure_set(v___f_1666_, 0, v_fst_1621_);
lean_closure_set(v___f_1666_, 1, v_fst_1660_);
v___f_1667_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__8___boxed), 3, 2);
lean_closure_set(v___f_1667_, 0, v_fst_1621_);
lean_closure_set(v___f_1667_, 1, v_fst_1660_);
lean_inc_n(v_fst_1609_, 2);
v___x_1668_ = lp_TensorEngine_PrimCheck_values(v_fst_1609_, v___f_1666_);
v___x_1669_ = lp_TensorEngine_PrimCheck_values(v_fst_1609_, v___f_1667_);
v___x_1670_ = l_List_appendTR___redArg(v___x_1668_, v___x_1669_);
v___x_1671_ = lp_TensorEngine_PrimCheck_values(v_fst_1609_, v___f_1665_);
v___x_1672_ = l_List_appendTR___redArg(v___x_1670_, v___x_1671_);
if (v_isShared_1664_ == 0)
{
lean_ctor_set(v___x_1663_, 0, v___x_1672_);
v___x_1674_ = v___x_1663_;
goto v_reusejp_1673_;
}
else
{
lean_object* v_reuseFailAlloc_1678_; 
v_reuseFailAlloc_1678_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1678_, 0, v___x_1672_);
lean_ctor_set(v_reuseFailAlloc_1678_, 1, v_snd_1661_);
v___x_1674_ = v_reuseFailAlloc_1678_;
goto v_reusejp_1673_;
}
v_reusejp_1673_:
{
lean_object* v___x_1676_; 
if (v_isShared_1659_ == 0)
{
lean_ctor_set(v___x_1658_, 0, v___x_1674_);
v___x_1676_ = v___x_1658_;
goto v_reusejp_1675_;
}
else
{
lean_object* v_reuseFailAlloc_1677_; 
v_reuseFailAlloc_1677_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1677_, 0, v___x_1674_);
v___x_1676_ = v_reuseFailAlloc_1677_;
goto v_reusejp_1675_;
}
v_reusejp_1675_:
{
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
else
{
lean_object* v___x_1681_; 
v___x_1681_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1681_) == 0)
{
lean_object* v_a_1682_; lean_object* v___x_1684_; uint8_t v_isShared_1685_; uint8_t v_isSharedCheck_1689_; 
v_a_1682_ = lean_ctor_get(v___x_1681_, 0);
v_isSharedCheck_1689_ = !lean_is_exclusive(v___x_1681_);
if (v_isSharedCheck_1689_ == 0)
{
v___x_1684_ = v___x_1681_;
v_isShared_1685_ = v_isSharedCheck_1689_;
goto v_resetjp_1683_;
}
else
{
lean_inc(v_a_1682_);
lean_dec(v___x_1681_);
v___x_1684_ = lean_box(0);
v_isShared_1685_ = v_isSharedCheck_1689_;
goto v_resetjp_1683_;
}
v_resetjp_1683_:
{
lean_object* v___x_1687_; 
if (v_isShared_1685_ == 0)
{
v___x_1687_ = v___x_1684_;
goto v_reusejp_1686_;
}
else
{
lean_object* v_reuseFailAlloc_1688_; 
v_reuseFailAlloc_1688_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1688_, 0, v_a_1682_);
v___x_1687_ = v_reuseFailAlloc_1688_;
goto v_reusejp_1686_;
}
v_reusejp_1686_:
{
return v___x_1687_;
}
}
}
else
{
lean_object* v_a_1690_; lean_object* v_fst_1691_; lean_object* v_snd_1692_; lean_object* v___x_1693_; 
v_a_1690_ = lean_ctor_get(v___x_1681_, 0);
lean_inc(v_a_1690_);
lean_dec_ref_known(v___x_1681_, 1);
v_fst_1691_ = lean_ctor_get(v_a_1690_, 0);
lean_inc_n(v_fst_1691_, 2);
v_snd_1692_ = lean_ctor_get(v_a_1690_, 1);
lean_inc(v_snd_1692_);
lean_dec(v_a_1690_);
v___x_1693_ = lp_TensorEngine_PrimCheck_vector(v_fst_1691_, v_snd_1692_);
if (lean_obj_tag(v___x_1693_) == 0)
{
lean_object* v_a_1694_; lean_object* v___x_1696_; uint8_t v_isShared_1697_; uint8_t v_isSharedCheck_1701_; 
lean_dec(v_fst_1691_);
v_a_1694_ = lean_ctor_get(v___x_1693_, 0);
v_isSharedCheck_1701_ = !lean_is_exclusive(v___x_1693_);
if (v_isSharedCheck_1701_ == 0)
{
v___x_1696_ = v___x_1693_;
v_isShared_1697_ = v_isSharedCheck_1701_;
goto v_resetjp_1695_;
}
else
{
lean_inc(v_a_1694_);
lean_dec(v___x_1693_);
v___x_1696_ = lean_box(0);
v_isShared_1697_ = v_isSharedCheck_1701_;
goto v_resetjp_1695_;
}
v_resetjp_1695_:
{
lean_object* v___x_1699_; 
if (v_isShared_1697_ == 0)
{
v___x_1699_ = v___x_1696_;
goto v_reusejp_1698_;
}
else
{
lean_object* v_reuseFailAlloc_1700_; 
v_reuseFailAlloc_1700_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1700_, 0, v_a_1694_);
v___x_1699_ = v_reuseFailAlloc_1700_;
goto v_reusejp_1698_;
}
v_reusejp_1698_:
{
return v___x_1699_;
}
}
}
else
{
lean_object* v_a_1702_; lean_object* v_fst_1703_; lean_object* v_snd_1704_; lean_object* v___x_1705_; 
v_a_1702_ = lean_ctor_get(v___x_1693_, 0);
lean_inc(v_a_1702_);
lean_dec_ref_known(v___x_1693_, 1);
v_fst_1703_ = lean_ctor_get(v_a_1702_, 0);
lean_inc(v_fst_1703_);
v_snd_1704_ = lean_ctor_get(v_a_1702_, 1);
lean_inc(v_snd_1704_);
lean_dec(v_a_1702_);
lean_inc(v_fst_1691_);
v___x_1705_ = lp_TensorEngine_PrimCheck_vector(v_fst_1691_, v_snd_1704_);
if (lean_obj_tag(v___x_1705_) == 0)
{
lean_object* v_a_1706_; lean_object* v___x_1708_; uint8_t v_isShared_1709_; uint8_t v_isSharedCheck_1713_; 
lean_dec(v_fst_1703_);
lean_dec(v_fst_1691_);
v_a_1706_ = lean_ctor_get(v___x_1705_, 0);
v_isSharedCheck_1713_ = !lean_is_exclusive(v___x_1705_);
if (v_isSharedCheck_1713_ == 0)
{
v___x_1708_ = v___x_1705_;
v_isShared_1709_ = v_isSharedCheck_1713_;
goto v_resetjp_1707_;
}
else
{
lean_inc(v_a_1706_);
lean_dec(v___x_1705_);
v___x_1708_ = lean_box(0);
v_isShared_1709_ = v_isSharedCheck_1713_;
goto v_resetjp_1707_;
}
v_resetjp_1707_:
{
lean_object* v___x_1711_; 
if (v_isShared_1709_ == 0)
{
v___x_1711_ = v___x_1708_;
goto v_reusejp_1710_;
}
else
{
lean_object* v_reuseFailAlloc_1712_; 
v_reuseFailAlloc_1712_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1712_, 0, v_a_1706_);
v___x_1711_ = v_reuseFailAlloc_1712_;
goto v_reusejp_1710_;
}
v_reusejp_1710_:
{
return v___x_1711_;
}
}
}
else
{
lean_object* v_a_1714_; lean_object* v_fst_1715_; lean_object* v_snd_1716_; lean_object* v___x_1717_; 
v_a_1714_ = lean_ctor_get(v___x_1705_, 0);
lean_inc(v_a_1714_);
lean_dec_ref_known(v___x_1705_, 1);
v_fst_1715_ = lean_ctor_get(v_a_1714_, 0);
lean_inc(v_fst_1715_);
v_snd_1716_ = lean_ctor_get(v_a_1714_, 1);
lean_inc(v_snd_1716_);
lean_dec(v_a_1714_);
lean_inc(v_fst_1691_);
v___x_1717_ = lp_TensorEngine_PrimCheck_vector(v_fst_1691_, v_snd_1716_);
if (lean_obj_tag(v___x_1717_) == 0)
{
lean_object* v_a_1718_; lean_object* v___x_1720_; uint8_t v_isShared_1721_; uint8_t v_isSharedCheck_1725_; 
lean_dec(v_fst_1715_);
lean_dec(v_fst_1703_);
lean_dec(v_fst_1691_);
v_a_1718_ = lean_ctor_get(v___x_1717_, 0);
v_isSharedCheck_1725_ = !lean_is_exclusive(v___x_1717_);
if (v_isSharedCheck_1725_ == 0)
{
v___x_1720_ = v___x_1717_;
v_isShared_1721_ = v_isSharedCheck_1725_;
goto v_resetjp_1719_;
}
else
{
lean_inc(v_a_1718_);
lean_dec(v___x_1717_);
v___x_1720_ = lean_box(0);
v_isShared_1721_ = v_isSharedCheck_1725_;
goto v_resetjp_1719_;
}
v_resetjp_1719_:
{
lean_object* v___x_1723_; 
if (v_isShared_1721_ == 0)
{
v___x_1723_ = v___x_1720_;
goto v_reusejp_1722_;
}
else
{
lean_object* v_reuseFailAlloc_1724_; 
v_reuseFailAlloc_1724_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1724_, 0, v_a_1718_);
v___x_1723_ = v_reuseFailAlloc_1724_;
goto v_reusejp_1722_;
}
v_reusejp_1722_:
{
return v___x_1723_;
}
}
}
else
{
lean_object* v_a_1726_; lean_object* v___x_1728_; uint8_t v_isShared_1729_; uint8_t v_isSharedCheck_1744_; 
v_a_1726_ = lean_ctor_get(v___x_1717_, 0);
v_isSharedCheck_1744_ = !lean_is_exclusive(v___x_1717_);
if (v_isSharedCheck_1744_ == 0)
{
v___x_1728_ = v___x_1717_;
v_isShared_1729_ = v_isSharedCheck_1744_;
goto v_resetjp_1727_;
}
else
{
lean_inc(v_a_1726_);
lean_dec(v___x_1717_);
v___x_1728_ = lean_box(0);
v_isShared_1729_ = v_isSharedCheck_1744_;
goto v_resetjp_1727_;
}
v_resetjp_1727_:
{
lean_object* v_fst_1730_; lean_object* v_snd_1731_; lean_object* v___x_1733_; uint8_t v_isShared_1734_; uint8_t v_isSharedCheck_1743_; 
v_fst_1730_ = lean_ctor_get(v_a_1726_, 0);
v_snd_1731_ = lean_ctor_get(v_a_1726_, 1);
v_isSharedCheck_1743_ = !lean_is_exclusive(v_a_1726_);
if (v_isSharedCheck_1743_ == 0)
{
v___x_1733_ = v_a_1726_;
v_isShared_1734_ = v_isSharedCheck_1743_;
goto v_resetjp_1732_;
}
else
{
lean_inc(v_snd_1731_);
lean_inc(v_fst_1730_);
lean_dec(v_a_1726_);
v___x_1733_ = lean_box(0);
v_isShared_1734_ = v_isSharedCheck_1743_;
goto v_resetjp_1732_;
}
v_resetjp_1732_:
{
lean_object* v___f_1735_; lean_object* v___x_1736_; lean_object* v___x_1738_; 
v___f_1735_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__9___boxed), 4, 3);
lean_closure_set(v___f_1735_, 0, v_fst_1703_);
lean_closure_set(v___f_1735_, 1, v_fst_1715_);
lean_closure_set(v___f_1735_, 2, v_fst_1730_);
v___x_1736_ = lp_TensorEngine_PrimCheck_values(v_fst_1691_, v___f_1735_);
if (v_isShared_1734_ == 0)
{
lean_ctor_set(v___x_1733_, 0, v___x_1736_);
v___x_1738_ = v___x_1733_;
goto v_reusejp_1737_;
}
else
{
lean_object* v_reuseFailAlloc_1742_; 
v_reuseFailAlloc_1742_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1742_, 0, v___x_1736_);
lean_ctor_set(v_reuseFailAlloc_1742_, 1, v_snd_1731_);
v___x_1738_ = v_reuseFailAlloc_1742_;
goto v_reusejp_1737_;
}
v_reusejp_1737_:
{
lean_object* v___x_1740_; 
if (v_isShared_1729_ == 0)
{
lean_ctor_set(v___x_1728_, 0, v___x_1738_);
v___x_1740_ = v___x_1728_;
goto v_reusejp_1739_;
}
else
{
lean_object* v_reuseFailAlloc_1741_; 
v_reuseFailAlloc_1741_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1741_, 0, v___x_1738_);
v___x_1740_ = v_reuseFailAlloc_1741_;
goto v_reusejp_1739_;
}
v_reusejp_1739_:
{
return v___x_1740_;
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
lean_object* v___x_1745_; 
v___x_1745_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1745_) == 0)
{
lean_object* v_a_1746_; lean_object* v___x_1748_; uint8_t v_isShared_1749_; uint8_t v_isSharedCheck_1753_; 
v_a_1746_ = lean_ctor_get(v___x_1745_, 0);
v_isSharedCheck_1753_ = !lean_is_exclusive(v___x_1745_);
if (v_isSharedCheck_1753_ == 0)
{
v___x_1748_ = v___x_1745_;
v_isShared_1749_ = v_isSharedCheck_1753_;
goto v_resetjp_1747_;
}
else
{
lean_inc(v_a_1746_);
lean_dec(v___x_1745_);
v___x_1748_ = lean_box(0);
v_isShared_1749_ = v_isSharedCheck_1753_;
goto v_resetjp_1747_;
}
v_resetjp_1747_:
{
lean_object* v___x_1751_; 
if (v_isShared_1749_ == 0)
{
v___x_1751_ = v___x_1748_;
goto v_reusejp_1750_;
}
else
{
lean_object* v_reuseFailAlloc_1752_; 
v_reuseFailAlloc_1752_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1752_, 0, v_a_1746_);
v___x_1751_ = v_reuseFailAlloc_1752_;
goto v_reusejp_1750_;
}
v_reusejp_1750_:
{
return v___x_1751_;
}
}
}
else
{
lean_object* v_a_1754_; lean_object* v_fst_1755_; lean_object* v_snd_1756_; lean_object* v___x_1757_; 
v_a_1754_ = lean_ctor_get(v___x_1745_, 0);
lean_inc(v_a_1754_);
lean_dec_ref_known(v___x_1745_, 1);
v_fst_1755_ = lean_ctor_get(v_a_1754_, 0);
lean_inc(v_fst_1755_);
v_snd_1756_ = lean_ctor_get(v_a_1754_, 1);
lean_inc(v_snd_1756_);
lean_dec(v_a_1754_);
v___x_1757_ = lp_TensorEngine_PrimCheck_float(v_snd_1756_);
if (lean_obj_tag(v___x_1757_) == 0)
{
lean_object* v_a_1758_; lean_object* v___x_1760_; uint8_t v_isShared_1761_; uint8_t v_isSharedCheck_1765_; 
lean_dec(v_fst_1755_);
v_a_1758_ = lean_ctor_get(v___x_1757_, 0);
v_isSharedCheck_1765_ = !lean_is_exclusive(v___x_1757_);
if (v_isSharedCheck_1765_ == 0)
{
v___x_1760_ = v___x_1757_;
v_isShared_1761_ = v_isSharedCheck_1765_;
goto v_resetjp_1759_;
}
else
{
lean_inc(v_a_1758_);
lean_dec(v___x_1757_);
v___x_1760_ = lean_box(0);
v_isShared_1761_ = v_isSharedCheck_1765_;
goto v_resetjp_1759_;
}
v_resetjp_1759_:
{
lean_object* v___x_1763_; 
if (v_isShared_1761_ == 0)
{
v___x_1763_ = v___x_1760_;
goto v_reusejp_1762_;
}
else
{
lean_object* v_reuseFailAlloc_1764_; 
v_reuseFailAlloc_1764_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1764_, 0, v_a_1758_);
v___x_1763_ = v_reuseFailAlloc_1764_;
goto v_reusejp_1762_;
}
v_reusejp_1762_:
{
return v___x_1763_;
}
}
}
else
{
lean_object* v_a_1766_; lean_object* v_fst_1767_; lean_object* v_snd_1768_; lean_object* v___x_1769_; 
v_a_1766_ = lean_ctor_get(v___x_1757_, 0);
lean_inc(v_a_1766_);
lean_dec_ref_known(v___x_1757_, 1);
v_fst_1767_ = lean_ctor_get(v_a_1766_, 0);
lean_inc(v_fst_1767_);
v_snd_1768_ = lean_ctor_get(v_a_1766_, 1);
lean_inc(v_snd_1768_);
lean_dec(v_a_1766_);
v___x_1769_ = lp_TensorEngine_PrimCheck_float(v_snd_1768_);
if (lean_obj_tag(v___x_1769_) == 0)
{
lean_object* v_a_1770_; lean_object* v___x_1772_; uint8_t v_isShared_1773_; uint8_t v_isSharedCheck_1777_; 
lean_dec(v_fst_1767_);
lean_dec(v_fst_1755_);
v_a_1770_ = lean_ctor_get(v___x_1769_, 0);
v_isSharedCheck_1777_ = !lean_is_exclusive(v___x_1769_);
if (v_isSharedCheck_1777_ == 0)
{
v___x_1772_ = v___x_1769_;
v_isShared_1773_ = v_isSharedCheck_1777_;
goto v_resetjp_1771_;
}
else
{
lean_inc(v_a_1770_);
lean_dec(v___x_1769_);
v___x_1772_ = lean_box(0);
v_isShared_1773_ = v_isSharedCheck_1777_;
goto v_resetjp_1771_;
}
v_resetjp_1771_:
{
lean_object* v___x_1775_; 
if (v_isShared_1773_ == 0)
{
v___x_1775_ = v___x_1772_;
goto v_reusejp_1774_;
}
else
{
lean_object* v_reuseFailAlloc_1776_; 
v_reuseFailAlloc_1776_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1776_, 0, v_a_1770_);
v___x_1775_ = v_reuseFailAlloc_1776_;
goto v_reusejp_1774_;
}
v_reusejp_1774_:
{
return v___x_1775_;
}
}
}
else
{
lean_object* v_a_1778_; lean_object* v_fst_1779_; lean_object* v_snd_1780_; lean_object* v___x_1781_; 
v_a_1778_ = lean_ctor_get(v___x_1769_, 0);
lean_inc(v_a_1778_);
lean_dec_ref_known(v___x_1769_, 1);
v_fst_1779_ = lean_ctor_get(v_a_1778_, 0);
lean_inc(v_fst_1779_);
v_snd_1780_ = lean_ctor_get(v_a_1778_, 1);
lean_inc(v_snd_1780_);
lean_dec(v_a_1778_);
lean_inc(v_fst_1755_);
v___x_1781_ = lp_TensorEngine_PrimCheck_vector(v_fst_1755_, v_snd_1780_);
if (lean_obj_tag(v___x_1781_) == 0)
{
lean_object* v_a_1782_; lean_object* v___x_1784_; uint8_t v_isShared_1785_; uint8_t v_isSharedCheck_1789_; 
lean_dec(v_fst_1779_);
lean_dec(v_fst_1767_);
lean_dec(v_fst_1755_);
v_a_1782_ = lean_ctor_get(v___x_1781_, 0);
v_isSharedCheck_1789_ = !lean_is_exclusive(v___x_1781_);
if (v_isSharedCheck_1789_ == 0)
{
v___x_1784_ = v___x_1781_;
v_isShared_1785_ = v_isSharedCheck_1789_;
goto v_resetjp_1783_;
}
else
{
lean_inc(v_a_1782_);
lean_dec(v___x_1781_);
v___x_1784_ = lean_box(0);
v_isShared_1785_ = v_isSharedCheck_1789_;
goto v_resetjp_1783_;
}
v_resetjp_1783_:
{
lean_object* v___x_1787_; 
if (v_isShared_1785_ == 0)
{
v___x_1787_ = v___x_1784_;
goto v_reusejp_1786_;
}
else
{
lean_object* v_reuseFailAlloc_1788_; 
v_reuseFailAlloc_1788_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1788_, 0, v_a_1782_);
v___x_1787_ = v_reuseFailAlloc_1788_;
goto v_reusejp_1786_;
}
v_reusejp_1786_:
{
return v___x_1787_;
}
}
}
else
{
lean_object* v_a_1790_; lean_object* v_fst_1791_; lean_object* v_snd_1792_; lean_object* v___x_1793_; 
v_a_1790_ = lean_ctor_get(v___x_1781_, 0);
lean_inc(v_a_1790_);
lean_dec_ref_known(v___x_1781_, 1);
v_fst_1791_ = lean_ctor_get(v_a_1790_, 0);
lean_inc(v_fst_1791_);
v_snd_1792_ = lean_ctor_get(v_a_1790_, 1);
lean_inc(v_snd_1792_);
lean_dec(v_a_1790_);
lean_inc(v_fst_1755_);
v___x_1793_ = lp_TensorEngine_PrimCheck_vector(v_fst_1755_, v_snd_1792_);
if (lean_obj_tag(v___x_1793_) == 0)
{
lean_object* v_a_1794_; lean_object* v___x_1796_; uint8_t v_isShared_1797_; uint8_t v_isSharedCheck_1801_; 
lean_dec(v_fst_1791_);
lean_dec(v_fst_1779_);
lean_dec(v_fst_1767_);
lean_dec(v_fst_1755_);
v_a_1794_ = lean_ctor_get(v___x_1793_, 0);
v_isSharedCheck_1801_ = !lean_is_exclusive(v___x_1793_);
if (v_isSharedCheck_1801_ == 0)
{
v___x_1796_ = v___x_1793_;
v_isShared_1797_ = v_isSharedCheck_1801_;
goto v_resetjp_1795_;
}
else
{
lean_inc(v_a_1794_);
lean_dec(v___x_1793_);
v___x_1796_ = lean_box(0);
v_isShared_1797_ = v_isSharedCheck_1801_;
goto v_resetjp_1795_;
}
v_resetjp_1795_:
{
lean_object* v___x_1799_; 
if (v_isShared_1797_ == 0)
{
v___x_1799_ = v___x_1796_;
goto v_reusejp_1798_;
}
else
{
lean_object* v_reuseFailAlloc_1800_; 
v_reuseFailAlloc_1800_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1800_, 0, v_a_1794_);
v___x_1799_ = v_reuseFailAlloc_1800_;
goto v_reusejp_1798_;
}
v_reusejp_1798_:
{
return v___x_1799_;
}
}
}
else
{
lean_object* v_a_1802_; lean_object* v_fst_1803_; lean_object* v_snd_1804_; lean_object* v___x_1805_; 
v_a_1802_ = lean_ctor_get(v___x_1793_, 0);
lean_inc(v_a_1802_);
lean_dec_ref_known(v___x_1793_, 1);
v_fst_1803_ = lean_ctor_get(v_a_1802_, 0);
lean_inc(v_fst_1803_);
v_snd_1804_ = lean_ctor_get(v_a_1802_, 1);
lean_inc(v_snd_1804_);
lean_dec(v_a_1802_);
lean_inc(v_fst_1755_);
v___x_1805_ = lp_TensorEngine_PrimCheck_vector(v_fst_1755_, v_snd_1804_);
if (lean_obj_tag(v___x_1805_) == 0)
{
lean_object* v_a_1806_; lean_object* v___x_1808_; uint8_t v_isShared_1809_; uint8_t v_isSharedCheck_1813_; 
lean_dec(v_fst_1803_);
lean_dec(v_fst_1791_);
lean_dec(v_fst_1779_);
lean_dec(v_fst_1767_);
lean_dec(v_fst_1755_);
v_a_1806_ = lean_ctor_get(v___x_1805_, 0);
v_isSharedCheck_1813_ = !lean_is_exclusive(v___x_1805_);
if (v_isSharedCheck_1813_ == 0)
{
v___x_1808_ = v___x_1805_;
v_isShared_1809_ = v_isSharedCheck_1813_;
goto v_resetjp_1807_;
}
else
{
lean_inc(v_a_1806_);
lean_dec(v___x_1805_);
v___x_1808_ = lean_box(0);
v_isShared_1809_ = v_isSharedCheck_1813_;
goto v_resetjp_1807_;
}
v_resetjp_1807_:
{
lean_object* v___x_1811_; 
if (v_isShared_1809_ == 0)
{
v___x_1811_ = v___x_1808_;
goto v_reusejp_1810_;
}
else
{
lean_object* v_reuseFailAlloc_1812_; 
v_reuseFailAlloc_1812_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1812_, 0, v_a_1806_);
v___x_1811_ = v_reuseFailAlloc_1812_;
goto v_reusejp_1810_;
}
v_reusejp_1810_:
{
return v___x_1811_;
}
}
}
else
{
lean_object* v_a_1814_; lean_object* v_fst_1815_; lean_object* v_snd_1816_; lean_object* v___x_1817_; 
v_a_1814_ = lean_ctor_get(v___x_1805_, 0);
lean_inc(v_a_1814_);
lean_dec_ref_known(v___x_1805_, 1);
v_fst_1815_ = lean_ctor_get(v_a_1814_, 0);
lean_inc(v_fst_1815_);
v_snd_1816_ = lean_ctor_get(v_a_1814_, 1);
lean_inc(v_snd_1816_);
lean_dec(v_a_1814_);
lean_inc(v_fst_1755_);
v___x_1817_ = lp_TensorEngine_PrimCheck_vector(v_fst_1755_, v_snd_1816_);
if (lean_obj_tag(v___x_1817_) == 0)
{
lean_object* v_a_1818_; lean_object* v___x_1820_; uint8_t v_isShared_1821_; uint8_t v_isSharedCheck_1825_; 
lean_dec(v_fst_1815_);
lean_dec(v_fst_1803_);
lean_dec(v_fst_1791_);
lean_dec(v_fst_1779_);
lean_dec(v_fst_1767_);
lean_dec(v_fst_1755_);
v_a_1818_ = lean_ctor_get(v___x_1817_, 0);
v_isSharedCheck_1825_ = !lean_is_exclusive(v___x_1817_);
if (v_isSharedCheck_1825_ == 0)
{
v___x_1820_ = v___x_1817_;
v_isShared_1821_ = v_isSharedCheck_1825_;
goto v_resetjp_1819_;
}
else
{
lean_inc(v_a_1818_);
lean_dec(v___x_1817_);
v___x_1820_ = lean_box(0);
v_isShared_1821_ = v_isSharedCheck_1825_;
goto v_resetjp_1819_;
}
v_resetjp_1819_:
{
lean_object* v___x_1823_; 
if (v_isShared_1821_ == 0)
{
v___x_1823_ = v___x_1820_;
goto v_reusejp_1822_;
}
else
{
lean_object* v_reuseFailAlloc_1824_; 
v_reuseFailAlloc_1824_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1824_, 0, v_a_1818_);
v___x_1823_ = v_reuseFailAlloc_1824_;
goto v_reusejp_1822_;
}
v_reusejp_1822_:
{
return v___x_1823_;
}
}
}
else
{
lean_object* v_a_1826_; lean_object* v___x_1828_; uint8_t v_isShared_1829_; uint8_t v_isSharedCheck_1850_; 
v_a_1826_ = lean_ctor_get(v___x_1817_, 0);
v_isSharedCheck_1850_ = !lean_is_exclusive(v___x_1817_);
if (v_isSharedCheck_1850_ == 0)
{
v___x_1828_ = v___x_1817_;
v_isShared_1829_ = v_isSharedCheck_1850_;
goto v_resetjp_1827_;
}
else
{
lean_inc(v_a_1826_);
lean_dec(v___x_1817_);
v___x_1828_ = lean_box(0);
v_isShared_1829_ = v_isSharedCheck_1850_;
goto v_resetjp_1827_;
}
v_resetjp_1827_:
{
lean_object* v_fst_1830_; lean_object* v_snd_1831_; lean_object* v___x_1833_; uint8_t v_isShared_1834_; uint8_t v_isSharedCheck_1849_; 
v_fst_1830_ = lean_ctor_get(v_a_1826_, 0);
v_snd_1831_ = lean_ctor_get(v_a_1826_, 1);
v_isSharedCheck_1849_ = !lean_is_exclusive(v_a_1826_);
if (v_isSharedCheck_1849_ == 0)
{
v___x_1833_ = v_a_1826_;
v_isShared_1834_ = v_isSharedCheck_1849_;
goto v_resetjp_1832_;
}
else
{
lean_inc(v_snd_1831_);
lean_inc(v_fst_1830_);
lean_dec(v_a_1826_);
v___x_1833_ = lean_box(0);
v_isShared_1834_ = v_isSharedCheck_1849_;
goto v_resetjp_1832_;
}
v_resetjp_1832_:
{
lean_object* v___f_1835_; lean_object* v___f_1836_; lean_object* v___f_1837_; lean_object* v___x_1838_; lean_object* v___x_1839_; lean_object* v___x_1840_; lean_object* v___x_1841_; lean_object* v___x_1842_; lean_object* v___x_1844_; 
lean_inc_n(v_fst_1830_, 2);
lean_inc_n(v_fst_1815_, 2);
lean_inc_n(v_fst_1803_, 2);
lean_inc_n(v_fst_1791_, 2);
lean_inc_n(v_fst_1779_, 2);
lean_inc_n(v_fst_1767_, 2);
lean_inc_n(v_fst_1755_, 5);
v___f_1835_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__10___boxed), 8, 7);
lean_closure_set(v___f_1835_, 0, v_fst_1755_);
lean_closure_set(v___f_1835_, 1, v_fst_1767_);
lean_closure_set(v___f_1835_, 2, v_fst_1779_);
lean_closure_set(v___f_1835_, 3, v_fst_1791_);
lean_closure_set(v___f_1835_, 4, v_fst_1803_);
lean_closure_set(v___f_1835_, 5, v_fst_1815_);
lean_closure_set(v___f_1835_, 6, v_fst_1830_);
v___f_1836_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__11___boxed), 8, 7);
lean_closure_set(v___f_1836_, 0, v_fst_1755_);
lean_closure_set(v___f_1836_, 1, v_fst_1767_);
lean_closure_set(v___f_1836_, 2, v_fst_1779_);
lean_closure_set(v___f_1836_, 3, v_fst_1791_);
lean_closure_set(v___f_1836_, 4, v_fst_1803_);
lean_closure_set(v___f_1836_, 5, v_fst_1815_);
lean_closure_set(v___f_1836_, 6, v_fst_1830_);
v___f_1837_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__12___boxed), 8, 7);
lean_closure_set(v___f_1837_, 0, v_fst_1755_);
lean_closure_set(v___f_1837_, 1, v_fst_1767_);
lean_closure_set(v___f_1837_, 2, v_fst_1779_);
lean_closure_set(v___f_1837_, 3, v_fst_1791_);
lean_closure_set(v___f_1837_, 4, v_fst_1803_);
lean_closure_set(v___f_1837_, 5, v_fst_1815_);
lean_closure_set(v___f_1837_, 6, v_fst_1830_);
v___x_1838_ = lp_TensorEngine_PrimCheck_values(v_fst_1755_, v___f_1837_);
v___x_1839_ = lp_TensorEngine_PrimCheck_values(v_fst_1755_, v___f_1836_);
v___x_1840_ = l_List_appendTR___redArg(v___x_1838_, v___x_1839_);
v___x_1841_ = lp_TensorEngine_PrimCheck_values(v_fst_1755_, v___f_1835_);
v___x_1842_ = l_List_appendTR___redArg(v___x_1840_, v___x_1841_);
if (v_isShared_1834_ == 0)
{
lean_ctor_set(v___x_1833_, 0, v___x_1842_);
v___x_1844_ = v___x_1833_;
goto v_reusejp_1843_;
}
else
{
lean_object* v_reuseFailAlloc_1848_; 
v_reuseFailAlloc_1848_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1848_, 0, v___x_1842_);
lean_ctor_set(v_reuseFailAlloc_1848_, 1, v_snd_1831_);
v___x_1844_ = v_reuseFailAlloc_1848_;
goto v_reusejp_1843_;
}
v_reusejp_1843_:
{
lean_object* v___x_1846_; 
if (v_isShared_1829_ == 0)
{
lean_ctor_set(v___x_1828_, 0, v___x_1844_);
v___x_1846_ = v___x_1828_;
goto v_reusejp_1845_;
}
else
{
lean_object* v_reuseFailAlloc_1847_; 
v_reuseFailAlloc_1847_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1847_, 0, v___x_1844_);
v___x_1846_ = v_reuseFailAlloc_1847_;
goto v_reusejp_1845_;
}
v_reusejp_1845_:
{
return v___x_1846_;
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
else
{
lean_object* v___x_1851_; 
v___x_1851_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1851_) == 0)
{
lean_object* v_a_1852_; lean_object* v___x_1854_; uint8_t v_isShared_1855_; uint8_t v_isSharedCheck_1859_; 
v_a_1852_ = lean_ctor_get(v___x_1851_, 0);
v_isSharedCheck_1859_ = !lean_is_exclusive(v___x_1851_);
if (v_isSharedCheck_1859_ == 0)
{
v___x_1854_ = v___x_1851_;
v_isShared_1855_ = v_isSharedCheck_1859_;
goto v_resetjp_1853_;
}
else
{
lean_inc(v_a_1852_);
lean_dec(v___x_1851_);
v___x_1854_ = lean_box(0);
v_isShared_1855_ = v_isSharedCheck_1859_;
goto v_resetjp_1853_;
}
v_resetjp_1853_:
{
lean_object* v___x_1857_; 
if (v_isShared_1855_ == 0)
{
v___x_1857_ = v___x_1854_;
goto v_reusejp_1856_;
}
else
{
lean_object* v_reuseFailAlloc_1858_; 
v_reuseFailAlloc_1858_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1858_, 0, v_a_1852_);
v___x_1857_ = v_reuseFailAlloc_1858_;
goto v_reusejp_1856_;
}
v_reusejp_1856_:
{
return v___x_1857_;
}
}
}
else
{
lean_object* v_a_1860_; lean_object* v_fst_1861_; lean_object* v_snd_1862_; lean_object* v___x_1863_; 
v_a_1860_ = lean_ctor_get(v___x_1851_, 0);
lean_inc(v_a_1860_);
lean_dec_ref_known(v___x_1851_, 1);
v_fst_1861_ = lean_ctor_get(v_a_1860_, 0);
lean_inc(v_fst_1861_);
v_snd_1862_ = lean_ctor_get(v_a_1860_, 1);
lean_inc(v_snd_1862_);
lean_dec(v_a_1860_);
v___x_1863_ = lp_TensorEngine_PrimCheck_float(v_snd_1862_);
if (lean_obj_tag(v___x_1863_) == 0)
{
lean_object* v_a_1864_; lean_object* v___x_1866_; uint8_t v_isShared_1867_; uint8_t v_isSharedCheck_1871_; 
lean_dec(v_fst_1861_);
v_a_1864_ = lean_ctor_get(v___x_1863_, 0);
v_isSharedCheck_1871_ = !lean_is_exclusive(v___x_1863_);
if (v_isSharedCheck_1871_ == 0)
{
v___x_1866_ = v___x_1863_;
v_isShared_1867_ = v_isSharedCheck_1871_;
goto v_resetjp_1865_;
}
else
{
lean_inc(v_a_1864_);
lean_dec(v___x_1863_);
v___x_1866_ = lean_box(0);
v_isShared_1867_ = v_isSharedCheck_1871_;
goto v_resetjp_1865_;
}
v_resetjp_1865_:
{
lean_object* v___x_1869_; 
if (v_isShared_1867_ == 0)
{
v___x_1869_ = v___x_1866_;
goto v_reusejp_1868_;
}
else
{
lean_object* v_reuseFailAlloc_1870_; 
v_reuseFailAlloc_1870_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1870_, 0, v_a_1864_);
v___x_1869_ = v_reuseFailAlloc_1870_;
goto v_reusejp_1868_;
}
v_reusejp_1868_:
{
return v___x_1869_;
}
}
}
else
{
lean_object* v_a_1872_; lean_object* v_fst_1873_; lean_object* v_snd_1874_; lean_object* v___x_1875_; 
v_a_1872_ = lean_ctor_get(v___x_1863_, 0);
lean_inc(v_a_1872_);
lean_dec_ref_known(v___x_1863_, 1);
v_fst_1873_ = lean_ctor_get(v_a_1872_, 0);
lean_inc(v_fst_1873_);
v_snd_1874_ = lean_ctor_get(v_a_1872_, 1);
lean_inc(v_snd_1874_);
lean_dec(v_a_1872_);
v___x_1875_ = lp_TensorEngine_PrimCheck_float(v_snd_1874_);
if (lean_obj_tag(v___x_1875_) == 0)
{
lean_object* v_a_1876_; lean_object* v___x_1878_; uint8_t v_isShared_1879_; uint8_t v_isSharedCheck_1883_; 
lean_dec(v_fst_1873_);
lean_dec(v_fst_1861_);
v_a_1876_ = lean_ctor_get(v___x_1875_, 0);
v_isSharedCheck_1883_ = !lean_is_exclusive(v___x_1875_);
if (v_isSharedCheck_1883_ == 0)
{
v___x_1878_ = v___x_1875_;
v_isShared_1879_ = v_isSharedCheck_1883_;
goto v_resetjp_1877_;
}
else
{
lean_inc(v_a_1876_);
lean_dec(v___x_1875_);
v___x_1878_ = lean_box(0);
v_isShared_1879_ = v_isSharedCheck_1883_;
goto v_resetjp_1877_;
}
v_resetjp_1877_:
{
lean_object* v___x_1881_; 
if (v_isShared_1879_ == 0)
{
v___x_1881_ = v___x_1878_;
goto v_reusejp_1880_;
}
else
{
lean_object* v_reuseFailAlloc_1882_; 
v_reuseFailAlloc_1882_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1882_, 0, v_a_1876_);
v___x_1881_ = v_reuseFailAlloc_1882_;
goto v_reusejp_1880_;
}
v_reusejp_1880_:
{
return v___x_1881_;
}
}
}
else
{
lean_object* v_a_1884_; lean_object* v_fst_1885_; lean_object* v_snd_1886_; lean_object* v___x_1887_; 
v_a_1884_ = lean_ctor_get(v___x_1875_, 0);
lean_inc(v_a_1884_);
lean_dec_ref_known(v___x_1875_, 1);
v_fst_1885_ = lean_ctor_get(v_a_1884_, 0);
lean_inc(v_fst_1885_);
v_snd_1886_ = lean_ctor_get(v_a_1884_, 1);
lean_inc(v_snd_1886_);
lean_dec(v_a_1884_);
lean_inc(v_fst_1861_);
v___x_1887_ = lp_TensorEngine_PrimCheck_vector(v_fst_1861_, v_snd_1886_);
if (lean_obj_tag(v___x_1887_) == 0)
{
lean_object* v_a_1888_; lean_object* v___x_1890_; uint8_t v_isShared_1891_; uint8_t v_isSharedCheck_1895_; 
lean_dec(v_fst_1885_);
lean_dec(v_fst_1873_);
lean_dec(v_fst_1861_);
v_a_1888_ = lean_ctor_get(v___x_1887_, 0);
v_isSharedCheck_1895_ = !lean_is_exclusive(v___x_1887_);
if (v_isSharedCheck_1895_ == 0)
{
v___x_1890_ = v___x_1887_;
v_isShared_1891_ = v_isSharedCheck_1895_;
goto v_resetjp_1889_;
}
else
{
lean_inc(v_a_1888_);
lean_dec(v___x_1887_);
v___x_1890_ = lean_box(0);
v_isShared_1891_ = v_isSharedCheck_1895_;
goto v_resetjp_1889_;
}
v_resetjp_1889_:
{
lean_object* v___x_1893_; 
if (v_isShared_1891_ == 0)
{
v___x_1893_ = v___x_1890_;
goto v_reusejp_1892_;
}
else
{
lean_object* v_reuseFailAlloc_1894_; 
v_reuseFailAlloc_1894_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1894_, 0, v_a_1888_);
v___x_1893_ = v_reuseFailAlloc_1894_;
goto v_reusejp_1892_;
}
v_reusejp_1892_:
{
return v___x_1893_;
}
}
}
else
{
lean_object* v_a_1896_; lean_object* v_fst_1897_; lean_object* v_snd_1898_; lean_object* v___x_1899_; 
v_a_1896_ = lean_ctor_get(v___x_1887_, 0);
lean_inc(v_a_1896_);
lean_dec_ref_known(v___x_1887_, 1);
v_fst_1897_ = lean_ctor_get(v_a_1896_, 0);
lean_inc(v_fst_1897_);
v_snd_1898_ = lean_ctor_get(v_a_1896_, 1);
lean_inc(v_snd_1898_);
lean_dec(v_a_1896_);
lean_inc(v_fst_1861_);
v___x_1899_ = lp_TensorEngine_PrimCheck_vector(v_fst_1861_, v_snd_1898_);
if (lean_obj_tag(v___x_1899_) == 0)
{
lean_object* v_a_1900_; lean_object* v___x_1902_; uint8_t v_isShared_1903_; uint8_t v_isSharedCheck_1907_; 
lean_dec(v_fst_1897_);
lean_dec(v_fst_1885_);
lean_dec(v_fst_1873_);
lean_dec(v_fst_1861_);
v_a_1900_ = lean_ctor_get(v___x_1899_, 0);
v_isSharedCheck_1907_ = !lean_is_exclusive(v___x_1899_);
if (v_isSharedCheck_1907_ == 0)
{
v___x_1902_ = v___x_1899_;
v_isShared_1903_ = v_isSharedCheck_1907_;
goto v_resetjp_1901_;
}
else
{
lean_inc(v_a_1900_);
lean_dec(v___x_1899_);
v___x_1902_ = lean_box(0);
v_isShared_1903_ = v_isSharedCheck_1907_;
goto v_resetjp_1901_;
}
v_resetjp_1901_:
{
lean_object* v___x_1905_; 
if (v_isShared_1903_ == 0)
{
v___x_1905_ = v___x_1902_;
goto v_reusejp_1904_;
}
else
{
lean_object* v_reuseFailAlloc_1906_; 
v_reuseFailAlloc_1906_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1906_, 0, v_a_1900_);
v___x_1905_ = v_reuseFailAlloc_1906_;
goto v_reusejp_1904_;
}
v_reusejp_1904_:
{
return v___x_1905_;
}
}
}
else
{
lean_object* v_a_1908_; lean_object* v_fst_1909_; lean_object* v_snd_1910_; lean_object* v___x_1911_; 
v_a_1908_ = lean_ctor_get(v___x_1899_, 0);
lean_inc(v_a_1908_);
lean_dec_ref_known(v___x_1899_, 1);
v_fst_1909_ = lean_ctor_get(v_a_1908_, 0);
lean_inc(v_fst_1909_);
v_snd_1910_ = lean_ctor_get(v_a_1908_, 1);
lean_inc(v_snd_1910_);
lean_dec(v_a_1908_);
lean_inc(v_fst_1861_);
v___x_1911_ = lp_TensorEngine_PrimCheck_vector(v_fst_1861_, v_snd_1910_);
if (lean_obj_tag(v___x_1911_) == 0)
{
lean_object* v_a_1912_; lean_object* v___x_1914_; uint8_t v_isShared_1915_; uint8_t v_isSharedCheck_1919_; 
lean_dec(v_fst_1909_);
lean_dec(v_fst_1897_);
lean_dec(v_fst_1885_);
lean_dec(v_fst_1873_);
lean_dec(v_fst_1861_);
v_a_1912_ = lean_ctor_get(v___x_1911_, 0);
v_isSharedCheck_1919_ = !lean_is_exclusive(v___x_1911_);
if (v_isSharedCheck_1919_ == 0)
{
v___x_1914_ = v___x_1911_;
v_isShared_1915_ = v_isSharedCheck_1919_;
goto v_resetjp_1913_;
}
else
{
lean_inc(v_a_1912_);
lean_dec(v___x_1911_);
v___x_1914_ = lean_box(0);
v_isShared_1915_ = v_isSharedCheck_1919_;
goto v_resetjp_1913_;
}
v_resetjp_1913_:
{
lean_object* v___x_1917_; 
if (v_isShared_1915_ == 0)
{
v___x_1917_ = v___x_1914_;
goto v_reusejp_1916_;
}
else
{
lean_object* v_reuseFailAlloc_1918_; 
v_reuseFailAlloc_1918_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1918_, 0, v_a_1912_);
v___x_1917_ = v_reuseFailAlloc_1918_;
goto v_reusejp_1916_;
}
v_reusejp_1916_:
{
return v___x_1917_;
}
}
}
else
{
lean_object* v_a_1920_; lean_object* v___x_1922_; uint8_t v_isShared_1923_; uint8_t v_isSharedCheck_1938_; 
v_a_1920_ = lean_ctor_get(v___x_1911_, 0);
v_isSharedCheck_1938_ = !lean_is_exclusive(v___x_1911_);
if (v_isSharedCheck_1938_ == 0)
{
v___x_1922_ = v___x_1911_;
v_isShared_1923_ = v_isSharedCheck_1938_;
goto v_resetjp_1921_;
}
else
{
lean_inc(v_a_1920_);
lean_dec(v___x_1911_);
v___x_1922_ = lean_box(0);
v_isShared_1923_ = v_isSharedCheck_1938_;
goto v_resetjp_1921_;
}
v_resetjp_1921_:
{
lean_object* v_fst_1924_; lean_object* v_snd_1925_; lean_object* v___x_1927_; uint8_t v_isShared_1928_; uint8_t v_isSharedCheck_1937_; 
v_fst_1924_ = lean_ctor_get(v_a_1920_, 0);
v_snd_1925_ = lean_ctor_get(v_a_1920_, 1);
v_isSharedCheck_1937_ = !lean_is_exclusive(v_a_1920_);
if (v_isSharedCheck_1937_ == 0)
{
v___x_1927_ = v_a_1920_;
v_isShared_1928_ = v_isSharedCheck_1937_;
goto v_resetjp_1926_;
}
else
{
lean_inc(v_snd_1925_);
lean_inc(v_fst_1924_);
lean_dec(v_a_1920_);
v___x_1927_ = lean_box(0);
v_isShared_1928_ = v_isSharedCheck_1937_;
goto v_resetjp_1926_;
}
v_resetjp_1926_:
{
lean_object* v___f_1929_; lean_object* v___x_1930_; lean_object* v___x_1932_; 
lean_inc(v_fst_1861_);
v___f_1929_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__13___boxed), 7, 6);
lean_closure_set(v___f_1929_, 0, v_fst_1861_);
lean_closure_set(v___f_1929_, 1, v_fst_1873_);
lean_closure_set(v___f_1929_, 2, v_fst_1885_);
lean_closure_set(v___f_1929_, 3, v_fst_1897_);
lean_closure_set(v___f_1929_, 4, v_fst_1909_);
lean_closure_set(v___f_1929_, 5, v_fst_1924_);
v___x_1930_ = lp_TensorEngine_PrimCheck_values(v_fst_1861_, v___f_1929_);
if (v_isShared_1928_ == 0)
{
lean_ctor_set(v___x_1927_, 0, v___x_1930_);
v___x_1932_ = v___x_1927_;
goto v_reusejp_1931_;
}
else
{
lean_object* v_reuseFailAlloc_1936_; 
v_reuseFailAlloc_1936_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1936_, 0, v___x_1930_);
lean_ctor_set(v_reuseFailAlloc_1936_, 1, v_snd_1925_);
v___x_1932_ = v_reuseFailAlloc_1936_;
goto v_reusejp_1931_;
}
v_reusejp_1931_:
{
lean_object* v___x_1934_; 
if (v_isShared_1923_ == 0)
{
lean_ctor_set(v___x_1922_, 0, v___x_1932_);
v___x_1934_ = v___x_1922_;
goto v_reusejp_1933_;
}
else
{
lean_object* v_reuseFailAlloc_1935_; 
v_reuseFailAlloc_1935_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1935_, 0, v___x_1932_);
v___x_1934_ = v_reuseFailAlloc_1935_;
goto v_reusejp_1933_;
}
v_reusejp_1933_:
{
return v___x_1934_;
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
else
{
lean_object* v___x_1939_; 
v___x_1939_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_1939_) == 0)
{
lean_object* v_a_1940_; lean_object* v___x_1942_; uint8_t v_isShared_1943_; uint8_t v_isSharedCheck_1947_; 
v_a_1940_ = lean_ctor_get(v___x_1939_, 0);
v_isSharedCheck_1947_ = !lean_is_exclusive(v___x_1939_);
if (v_isSharedCheck_1947_ == 0)
{
v___x_1942_ = v___x_1939_;
v_isShared_1943_ = v_isSharedCheck_1947_;
goto v_resetjp_1941_;
}
else
{
lean_inc(v_a_1940_);
lean_dec(v___x_1939_);
v___x_1942_ = lean_box(0);
v_isShared_1943_ = v_isSharedCheck_1947_;
goto v_resetjp_1941_;
}
v_resetjp_1941_:
{
lean_object* v___x_1945_; 
if (v_isShared_1943_ == 0)
{
v___x_1945_ = v___x_1942_;
goto v_reusejp_1944_;
}
else
{
lean_object* v_reuseFailAlloc_1946_; 
v_reuseFailAlloc_1946_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1946_, 0, v_a_1940_);
v___x_1945_ = v_reuseFailAlloc_1946_;
goto v_reusejp_1944_;
}
v_reusejp_1944_:
{
return v___x_1945_;
}
}
}
else
{
lean_object* v_a_1948_; lean_object* v_fst_1949_; lean_object* v_snd_1950_; lean_object* v___x_1951_; 
v_a_1948_ = lean_ctor_get(v___x_1939_, 0);
lean_inc(v_a_1948_);
lean_dec_ref_known(v___x_1939_, 1);
v_fst_1949_ = lean_ctor_get(v_a_1948_, 0);
lean_inc(v_fst_1949_);
v_snd_1950_ = lean_ctor_get(v_a_1948_, 1);
lean_inc(v_snd_1950_);
lean_dec(v_a_1948_);
v___x_1951_ = lp_TensorEngine_PrimCheck_float(v_snd_1950_);
if (lean_obj_tag(v___x_1951_) == 0)
{
lean_object* v_a_1952_; lean_object* v___x_1954_; uint8_t v_isShared_1955_; uint8_t v_isSharedCheck_1959_; 
lean_dec(v_fst_1949_);
v_a_1952_ = lean_ctor_get(v___x_1951_, 0);
v_isSharedCheck_1959_ = !lean_is_exclusive(v___x_1951_);
if (v_isSharedCheck_1959_ == 0)
{
v___x_1954_ = v___x_1951_;
v_isShared_1955_ = v_isSharedCheck_1959_;
goto v_resetjp_1953_;
}
else
{
lean_inc(v_a_1952_);
lean_dec(v___x_1951_);
v___x_1954_ = lean_box(0);
v_isShared_1955_ = v_isSharedCheck_1959_;
goto v_resetjp_1953_;
}
v_resetjp_1953_:
{
lean_object* v___x_1957_; 
if (v_isShared_1955_ == 0)
{
v___x_1957_ = v___x_1954_;
goto v_reusejp_1956_;
}
else
{
lean_object* v_reuseFailAlloc_1958_; 
v_reuseFailAlloc_1958_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1958_, 0, v_a_1952_);
v___x_1957_ = v_reuseFailAlloc_1958_;
goto v_reusejp_1956_;
}
v_reusejp_1956_:
{
return v___x_1957_;
}
}
}
else
{
lean_object* v_a_1960_; lean_object* v_fst_1961_; lean_object* v_snd_1962_; lean_object* v___x_1963_; 
v_a_1960_ = lean_ctor_get(v___x_1951_, 0);
lean_inc(v_a_1960_);
lean_dec_ref_known(v___x_1951_, 1);
v_fst_1961_ = lean_ctor_get(v_a_1960_, 0);
lean_inc(v_fst_1961_);
v_snd_1962_ = lean_ctor_get(v_a_1960_, 1);
lean_inc(v_snd_1962_);
lean_dec(v_a_1960_);
v___x_1963_ = lp_TensorEngine_PrimCheck_float(v_snd_1962_);
if (lean_obj_tag(v___x_1963_) == 0)
{
lean_object* v_a_1964_; lean_object* v___x_1966_; uint8_t v_isShared_1967_; uint8_t v_isSharedCheck_1971_; 
lean_dec(v_fst_1961_);
lean_dec(v_fst_1949_);
v_a_1964_ = lean_ctor_get(v___x_1963_, 0);
v_isSharedCheck_1971_ = !lean_is_exclusive(v___x_1963_);
if (v_isSharedCheck_1971_ == 0)
{
v___x_1966_ = v___x_1963_;
v_isShared_1967_ = v_isSharedCheck_1971_;
goto v_resetjp_1965_;
}
else
{
lean_inc(v_a_1964_);
lean_dec(v___x_1963_);
v___x_1966_ = lean_box(0);
v_isShared_1967_ = v_isSharedCheck_1971_;
goto v_resetjp_1965_;
}
v_resetjp_1965_:
{
lean_object* v___x_1969_; 
if (v_isShared_1967_ == 0)
{
v___x_1969_ = v___x_1966_;
goto v_reusejp_1968_;
}
else
{
lean_object* v_reuseFailAlloc_1970_; 
v_reuseFailAlloc_1970_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1970_, 0, v_a_1964_);
v___x_1969_ = v_reuseFailAlloc_1970_;
goto v_reusejp_1968_;
}
v_reusejp_1968_:
{
return v___x_1969_;
}
}
}
else
{
lean_object* v_a_1972_; lean_object* v_fst_1973_; lean_object* v_snd_1974_; lean_object* v___x_1976_; uint8_t v_isShared_1977_; uint8_t v_isSharedCheck_2012_; 
v_a_1972_ = lean_ctor_get(v___x_1963_, 0);
lean_inc(v_a_1972_);
lean_dec_ref_known(v___x_1963_, 1);
v_fst_1973_ = lean_ctor_get(v_a_1972_, 0);
v_snd_1974_ = lean_ctor_get(v_a_1972_, 1);
v_isSharedCheck_2012_ = !lean_is_exclusive(v_a_1972_);
if (v_isSharedCheck_2012_ == 0)
{
v___x_1976_ = v_a_1972_;
v_isShared_1977_ = v_isSharedCheck_2012_;
goto v_resetjp_1975_;
}
else
{
lean_inc(v_snd_1974_);
lean_inc(v_fst_1973_);
lean_dec(v_a_1972_);
v___x_1976_ = lean_box(0);
v_isShared_1977_ = v_isSharedCheck_2012_;
goto v_resetjp_1975_;
}
v_resetjp_1975_:
{
lean_object* v___x_1978_; 
lean_inc(v_fst_1949_);
v___x_1978_ = lp_TensorEngine_PrimCheck_vector(v_fst_1949_, v_snd_1974_);
if (lean_obj_tag(v___x_1978_) == 0)
{
lean_object* v_a_1979_; lean_object* v___x_1981_; uint8_t v_isShared_1982_; uint8_t v_isSharedCheck_1986_; 
lean_del_object(v___x_1976_);
lean_dec(v_fst_1973_);
lean_dec(v_fst_1961_);
lean_dec(v_fst_1949_);
v_a_1979_ = lean_ctor_get(v___x_1978_, 0);
v_isSharedCheck_1986_ = !lean_is_exclusive(v___x_1978_);
if (v_isSharedCheck_1986_ == 0)
{
v___x_1981_ = v___x_1978_;
v_isShared_1982_ = v_isSharedCheck_1986_;
goto v_resetjp_1980_;
}
else
{
lean_inc(v_a_1979_);
lean_dec(v___x_1978_);
v___x_1981_ = lean_box(0);
v_isShared_1982_ = v_isSharedCheck_1986_;
goto v_resetjp_1980_;
}
v_resetjp_1980_:
{
lean_object* v___x_1984_; 
if (v_isShared_1982_ == 0)
{
v___x_1984_ = v___x_1981_;
goto v_reusejp_1983_;
}
else
{
lean_object* v_reuseFailAlloc_1985_; 
v_reuseFailAlloc_1985_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1985_, 0, v_a_1979_);
v___x_1984_ = v_reuseFailAlloc_1985_;
goto v_reusejp_1983_;
}
v_reusejp_1983_:
{
return v___x_1984_;
}
}
}
else
{
lean_object* v_a_1987_; lean_object* v___x_1989_; uint8_t v_isShared_1990_; uint8_t v_isSharedCheck_2011_; 
v_a_1987_ = lean_ctor_get(v___x_1978_, 0);
v_isSharedCheck_2011_ = !lean_is_exclusive(v___x_1978_);
if (v_isSharedCheck_2011_ == 0)
{
v___x_1989_ = v___x_1978_;
v_isShared_1990_ = v_isSharedCheck_2011_;
goto v_resetjp_1988_;
}
else
{
lean_inc(v_a_1987_);
lean_dec(v___x_1978_);
v___x_1989_ = lean_box(0);
v_isShared_1990_ = v_isSharedCheck_2011_;
goto v_resetjp_1988_;
}
v_resetjp_1988_:
{
lean_object* v_fst_1991_; lean_object* v_snd_1992_; lean_object* v___x_1994_; uint8_t v_isShared_1995_; uint8_t v_isSharedCheck_2010_; 
v_fst_1991_ = lean_ctor_get(v_a_1987_, 0);
v_snd_1992_ = lean_ctor_get(v_a_1987_, 1);
v_isSharedCheck_2010_ = !lean_is_exclusive(v_a_1987_);
if (v_isSharedCheck_2010_ == 0)
{
v___x_1994_ = v_a_1987_;
v_isShared_1995_ = v_isSharedCheck_2010_;
goto v_resetjp_1993_;
}
else
{
lean_inc(v_snd_1992_);
lean_inc(v_fst_1991_);
lean_dec(v_a_1987_);
v___x_1994_ = lean_box(0);
v_isShared_1995_ = v_isSharedCheck_2010_;
goto v_resetjp_1993_;
}
v_resetjp_1993_:
{
double v___x_1996_; double v___x_1997_; double v___x_1998_; lean_object* v___x_1999_; lean_object* v___x_2000_; lean_object* v___x_2002_; 
v___x_1996_ = lean_unbox_float(v_fst_1961_);
lean_dec(v_fst_1961_);
v___x_1997_ = lean_unbox_float(v_fst_1973_);
lean_dec(v_fst_1973_);
v___x_1998_ = lp_TensorEngine_TensorEngine_Ops_residualStack___at___00run_spec__12(v_fst_1949_, v___x_1996_, v___x_1997_, v_fst_1991_);
v___x_1999_ = lean_box(0);
v___x_2000_ = lean_box_float(v___x_1998_);
if (v_isShared_1977_ == 0)
{
lean_ctor_set_tag(v___x_1976_, 1);
lean_ctor_set(v___x_1976_, 1, v___x_1999_);
lean_ctor_set(v___x_1976_, 0, v___x_2000_);
v___x_2002_ = v___x_1976_;
goto v_reusejp_2001_;
}
else
{
lean_object* v_reuseFailAlloc_2009_; 
v_reuseFailAlloc_2009_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2009_, 0, v___x_2000_);
lean_ctor_set(v_reuseFailAlloc_2009_, 1, v___x_1999_);
v___x_2002_ = v_reuseFailAlloc_2009_;
goto v_reusejp_2001_;
}
v_reusejp_2001_:
{
lean_object* v___x_2004_; 
if (v_isShared_1995_ == 0)
{
lean_ctor_set(v___x_1994_, 0, v___x_2002_);
v___x_2004_ = v___x_1994_;
goto v_reusejp_2003_;
}
else
{
lean_object* v_reuseFailAlloc_2008_; 
v_reuseFailAlloc_2008_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2008_, 0, v___x_2002_);
lean_ctor_set(v_reuseFailAlloc_2008_, 1, v_snd_1992_);
v___x_2004_ = v_reuseFailAlloc_2008_;
goto v_reusejp_2003_;
}
v_reusejp_2003_:
{
lean_object* v___x_2006_; 
if (v_isShared_1990_ == 0)
{
lean_ctor_set(v___x_1989_, 0, v___x_2004_);
v___x_2006_ = v___x_1989_;
goto v_reusejp_2005_;
}
else
{
lean_object* v_reuseFailAlloc_2007_; 
v_reuseFailAlloc_2007_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2007_, 0, v___x_2004_);
v___x_2006_ = v_reuseFailAlloc_2007_;
goto v_reusejp_2005_;
}
v_reusejp_2005_:
{
return v___x_2006_;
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
else
{
lean_object* v___x_2013_; 
v___x_2013_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2013_) == 0)
{
lean_object* v_a_2014_; lean_object* v___x_2016_; uint8_t v_isShared_2017_; uint8_t v_isSharedCheck_2021_; 
v_a_2014_ = lean_ctor_get(v___x_2013_, 0);
v_isSharedCheck_2021_ = !lean_is_exclusive(v___x_2013_);
if (v_isSharedCheck_2021_ == 0)
{
v___x_2016_ = v___x_2013_;
v_isShared_2017_ = v_isSharedCheck_2021_;
goto v_resetjp_2015_;
}
else
{
lean_inc(v_a_2014_);
lean_dec(v___x_2013_);
v___x_2016_ = lean_box(0);
v_isShared_2017_ = v_isSharedCheck_2021_;
goto v_resetjp_2015_;
}
v_resetjp_2015_:
{
lean_object* v___x_2019_; 
if (v_isShared_2017_ == 0)
{
v___x_2019_ = v___x_2016_;
goto v_reusejp_2018_;
}
else
{
lean_object* v_reuseFailAlloc_2020_; 
v_reuseFailAlloc_2020_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2020_, 0, v_a_2014_);
v___x_2019_ = v_reuseFailAlloc_2020_;
goto v_reusejp_2018_;
}
v_reusejp_2018_:
{
return v___x_2019_;
}
}
}
else
{
lean_object* v_a_2022_; lean_object* v_fst_2023_; lean_object* v_snd_2024_; lean_object* v___x_2025_; 
v_a_2022_ = lean_ctor_get(v___x_2013_, 0);
lean_inc(v_a_2022_);
lean_dec_ref_known(v___x_2013_, 1);
v_fst_2023_ = lean_ctor_get(v_a_2022_, 0);
lean_inc(v_fst_2023_);
v_snd_2024_ = lean_ctor_get(v_a_2022_, 1);
lean_inc(v_snd_2024_);
lean_dec(v_a_2022_);
v___x_2025_ = lp_TensorEngine_PrimCheck_float(v_snd_2024_);
if (lean_obj_tag(v___x_2025_) == 0)
{
lean_object* v_a_2026_; lean_object* v___x_2028_; uint8_t v_isShared_2029_; uint8_t v_isSharedCheck_2033_; 
lean_dec(v_fst_2023_);
v_a_2026_ = lean_ctor_get(v___x_2025_, 0);
v_isSharedCheck_2033_ = !lean_is_exclusive(v___x_2025_);
if (v_isSharedCheck_2033_ == 0)
{
v___x_2028_ = v___x_2025_;
v_isShared_2029_ = v_isSharedCheck_2033_;
goto v_resetjp_2027_;
}
else
{
lean_inc(v_a_2026_);
lean_dec(v___x_2025_);
v___x_2028_ = lean_box(0);
v_isShared_2029_ = v_isSharedCheck_2033_;
goto v_resetjp_2027_;
}
v_resetjp_2027_:
{
lean_object* v___x_2031_; 
if (v_isShared_2029_ == 0)
{
v___x_2031_ = v___x_2028_;
goto v_reusejp_2030_;
}
else
{
lean_object* v_reuseFailAlloc_2032_; 
v_reuseFailAlloc_2032_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2032_, 0, v_a_2026_);
v___x_2031_ = v_reuseFailAlloc_2032_;
goto v_reusejp_2030_;
}
v_reusejp_2030_:
{
return v___x_2031_;
}
}
}
else
{
lean_object* v_a_2034_; lean_object* v_fst_2035_; lean_object* v_snd_2036_; lean_object* v___x_2037_; 
v_a_2034_ = lean_ctor_get(v___x_2025_, 0);
lean_inc(v_a_2034_);
lean_dec_ref_known(v___x_2025_, 1);
v_fst_2035_ = lean_ctor_get(v_a_2034_, 0);
lean_inc(v_fst_2035_);
v_snd_2036_ = lean_ctor_get(v_a_2034_, 1);
lean_inc(v_snd_2036_);
lean_dec(v_a_2034_);
lean_inc(v_fst_2023_);
v___x_2037_ = lp_TensorEngine_PrimCheck_vector(v_fst_2023_, v_snd_2036_);
if (lean_obj_tag(v___x_2037_) == 0)
{
lean_object* v_a_2038_; lean_object* v___x_2040_; uint8_t v_isShared_2041_; uint8_t v_isSharedCheck_2045_; 
lean_dec(v_fst_2035_);
lean_dec(v_fst_2023_);
v_a_2038_ = lean_ctor_get(v___x_2037_, 0);
v_isSharedCheck_2045_ = !lean_is_exclusive(v___x_2037_);
if (v_isSharedCheck_2045_ == 0)
{
v___x_2040_ = v___x_2037_;
v_isShared_2041_ = v_isSharedCheck_2045_;
goto v_resetjp_2039_;
}
else
{
lean_inc(v_a_2038_);
lean_dec(v___x_2037_);
v___x_2040_ = lean_box(0);
v_isShared_2041_ = v_isSharedCheck_2045_;
goto v_resetjp_2039_;
}
v_resetjp_2039_:
{
lean_object* v___x_2043_; 
if (v_isShared_2041_ == 0)
{
v___x_2043_ = v___x_2040_;
goto v_reusejp_2042_;
}
else
{
lean_object* v_reuseFailAlloc_2044_; 
v_reuseFailAlloc_2044_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2044_, 0, v_a_2038_);
v___x_2043_ = v_reuseFailAlloc_2044_;
goto v_reusejp_2042_;
}
v_reusejp_2042_:
{
return v___x_2043_;
}
}
}
else
{
lean_object* v_a_2046_; lean_object* v_fst_2047_; lean_object* v_snd_2048_; lean_object* v___x_2049_; 
v_a_2046_ = lean_ctor_get(v___x_2037_, 0);
lean_inc(v_a_2046_);
lean_dec_ref_known(v___x_2037_, 1);
v_fst_2047_ = lean_ctor_get(v_a_2046_, 0);
lean_inc(v_fst_2047_);
v_snd_2048_ = lean_ctor_get(v_a_2046_, 1);
lean_inc(v_snd_2048_);
lean_dec(v_a_2046_);
lean_inc(v_fst_2023_);
v___x_2049_ = lp_TensorEngine_PrimCheck_vector(v_fst_2023_, v_snd_2048_);
if (lean_obj_tag(v___x_2049_) == 0)
{
lean_object* v_a_2050_; lean_object* v___x_2052_; uint8_t v_isShared_2053_; uint8_t v_isSharedCheck_2057_; 
lean_dec(v_fst_2047_);
lean_dec(v_fst_2035_);
lean_dec(v_fst_2023_);
v_a_2050_ = lean_ctor_get(v___x_2049_, 0);
v_isSharedCheck_2057_ = !lean_is_exclusive(v___x_2049_);
if (v_isSharedCheck_2057_ == 0)
{
v___x_2052_ = v___x_2049_;
v_isShared_2053_ = v_isSharedCheck_2057_;
goto v_resetjp_2051_;
}
else
{
lean_inc(v_a_2050_);
lean_dec(v___x_2049_);
v___x_2052_ = lean_box(0);
v_isShared_2053_ = v_isSharedCheck_2057_;
goto v_resetjp_2051_;
}
v_resetjp_2051_:
{
lean_object* v___x_2055_; 
if (v_isShared_2053_ == 0)
{
v___x_2055_ = v___x_2052_;
goto v_reusejp_2054_;
}
else
{
lean_object* v_reuseFailAlloc_2056_; 
v_reuseFailAlloc_2056_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2056_, 0, v_a_2050_);
v___x_2055_ = v_reuseFailAlloc_2056_;
goto v_reusejp_2054_;
}
v_reusejp_2054_:
{
return v___x_2055_;
}
}
}
else
{
lean_object* v_a_2058_; lean_object* v___x_2060_; uint8_t v_isShared_2061_; uint8_t v_isSharedCheck_2076_; 
v_a_2058_ = lean_ctor_get(v___x_2049_, 0);
v_isSharedCheck_2076_ = !lean_is_exclusive(v___x_2049_);
if (v_isSharedCheck_2076_ == 0)
{
v___x_2060_ = v___x_2049_;
v_isShared_2061_ = v_isSharedCheck_2076_;
goto v_resetjp_2059_;
}
else
{
lean_inc(v_a_2058_);
lean_dec(v___x_2049_);
v___x_2060_ = lean_box(0);
v_isShared_2061_ = v_isSharedCheck_2076_;
goto v_resetjp_2059_;
}
v_resetjp_2059_:
{
lean_object* v_fst_2062_; lean_object* v_snd_2063_; lean_object* v___x_2065_; uint8_t v_isShared_2066_; uint8_t v_isSharedCheck_2075_; 
v_fst_2062_ = lean_ctor_get(v_a_2058_, 0);
v_snd_2063_ = lean_ctor_get(v_a_2058_, 1);
v_isSharedCheck_2075_ = !lean_is_exclusive(v_a_2058_);
if (v_isSharedCheck_2075_ == 0)
{
v___x_2065_ = v_a_2058_;
v_isShared_2066_ = v_isSharedCheck_2075_;
goto v_resetjp_2064_;
}
else
{
lean_inc(v_snd_2063_);
lean_inc(v_fst_2062_);
lean_dec(v_a_2058_);
v___x_2065_ = lean_box(0);
v_isShared_2066_ = v_isSharedCheck_2075_;
goto v_resetjp_2064_;
}
v_resetjp_2064_:
{
lean_object* v___f_2067_; lean_object* v___x_2068_; lean_object* v___x_2070_; 
v___f_2067_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__14___boxed), 4, 3);
lean_closure_set(v___f_2067_, 0, v_fst_2047_);
lean_closure_set(v___f_2067_, 1, v_fst_2062_);
lean_closure_set(v___f_2067_, 2, v_fst_2035_);
v___x_2068_ = lp_TensorEngine_PrimCheck_values(v_fst_2023_, v___f_2067_);
if (v_isShared_2066_ == 0)
{
lean_ctor_set(v___x_2065_, 0, v___x_2068_);
v___x_2070_ = v___x_2065_;
goto v_reusejp_2069_;
}
else
{
lean_object* v_reuseFailAlloc_2074_; 
v_reuseFailAlloc_2074_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2074_, 0, v___x_2068_);
lean_ctor_set(v_reuseFailAlloc_2074_, 1, v_snd_2063_);
v___x_2070_ = v_reuseFailAlloc_2074_;
goto v_reusejp_2069_;
}
v_reusejp_2069_:
{
lean_object* v___x_2072_; 
if (v_isShared_2061_ == 0)
{
lean_ctor_set(v___x_2060_, 0, v___x_2070_);
v___x_2072_ = v___x_2060_;
goto v_reusejp_2071_;
}
else
{
lean_object* v_reuseFailAlloc_2073_; 
v_reuseFailAlloc_2073_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2073_, 0, v___x_2070_);
v___x_2072_ = v_reuseFailAlloc_2073_;
goto v_reusejp_2071_;
}
v_reusejp_2071_:
{
return v___x_2072_;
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
lean_object* v___x_2077_; 
v___x_2077_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2077_) == 0)
{
lean_object* v_a_2078_; lean_object* v___x_2080_; uint8_t v_isShared_2081_; uint8_t v_isSharedCheck_2085_; 
v_a_2078_ = lean_ctor_get(v___x_2077_, 0);
v_isSharedCheck_2085_ = !lean_is_exclusive(v___x_2077_);
if (v_isSharedCheck_2085_ == 0)
{
v___x_2080_ = v___x_2077_;
v_isShared_2081_ = v_isSharedCheck_2085_;
goto v_resetjp_2079_;
}
else
{
lean_inc(v_a_2078_);
lean_dec(v___x_2077_);
v___x_2080_ = lean_box(0);
v_isShared_2081_ = v_isSharedCheck_2085_;
goto v_resetjp_2079_;
}
v_resetjp_2079_:
{
lean_object* v___x_2083_; 
if (v_isShared_2081_ == 0)
{
v___x_2083_ = v___x_2080_;
goto v_reusejp_2082_;
}
else
{
lean_object* v_reuseFailAlloc_2084_; 
v_reuseFailAlloc_2084_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2084_, 0, v_a_2078_);
v___x_2083_ = v_reuseFailAlloc_2084_;
goto v_reusejp_2082_;
}
v_reusejp_2082_:
{
return v___x_2083_;
}
}
}
else
{
lean_object* v_a_2086_; lean_object* v_fst_2087_; lean_object* v_snd_2088_; lean_object* v___x_2089_; 
v_a_2086_ = lean_ctor_get(v___x_2077_, 0);
lean_inc(v_a_2086_);
lean_dec_ref_known(v___x_2077_, 1);
v_fst_2087_ = lean_ctor_get(v_a_2086_, 0);
lean_inc(v_fst_2087_);
v_snd_2088_ = lean_ctor_get(v_a_2086_, 1);
lean_inc(v_snd_2088_);
lean_dec(v_a_2086_);
v___x_2089_ = lp_TensorEngine_PrimCheck_float(v_snd_2088_);
if (lean_obj_tag(v___x_2089_) == 0)
{
lean_object* v_a_2090_; lean_object* v___x_2092_; uint8_t v_isShared_2093_; uint8_t v_isSharedCheck_2097_; 
lean_dec(v_fst_2087_);
v_a_2090_ = lean_ctor_get(v___x_2089_, 0);
v_isSharedCheck_2097_ = !lean_is_exclusive(v___x_2089_);
if (v_isSharedCheck_2097_ == 0)
{
v___x_2092_ = v___x_2089_;
v_isShared_2093_ = v_isSharedCheck_2097_;
goto v_resetjp_2091_;
}
else
{
lean_inc(v_a_2090_);
lean_dec(v___x_2089_);
v___x_2092_ = lean_box(0);
v_isShared_2093_ = v_isSharedCheck_2097_;
goto v_resetjp_2091_;
}
v_resetjp_2091_:
{
lean_object* v___x_2095_; 
if (v_isShared_2093_ == 0)
{
v___x_2095_ = v___x_2092_;
goto v_reusejp_2094_;
}
else
{
lean_object* v_reuseFailAlloc_2096_; 
v_reuseFailAlloc_2096_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2096_, 0, v_a_2090_);
v___x_2095_ = v_reuseFailAlloc_2096_;
goto v_reusejp_2094_;
}
v_reusejp_2094_:
{
return v___x_2095_;
}
}
}
else
{
lean_object* v_a_2098_; lean_object* v_fst_2099_; lean_object* v_snd_2100_; lean_object* v___x_2101_; 
v_a_2098_ = lean_ctor_get(v___x_2089_, 0);
lean_inc(v_a_2098_);
lean_dec_ref_known(v___x_2089_, 1);
v_fst_2099_ = lean_ctor_get(v_a_2098_, 0);
lean_inc(v_fst_2099_);
v_snd_2100_ = lean_ctor_get(v_a_2098_, 1);
lean_inc(v_snd_2100_);
lean_dec(v_a_2098_);
lean_inc(v_fst_2087_);
v___x_2101_ = lp_TensorEngine_PrimCheck_vector(v_fst_2087_, v_snd_2100_);
if (lean_obj_tag(v___x_2101_) == 0)
{
lean_object* v_a_2102_; lean_object* v___x_2104_; uint8_t v_isShared_2105_; uint8_t v_isSharedCheck_2109_; 
lean_dec(v_fst_2099_);
lean_dec(v_fst_2087_);
v_a_2102_ = lean_ctor_get(v___x_2101_, 0);
v_isSharedCheck_2109_ = !lean_is_exclusive(v___x_2101_);
if (v_isSharedCheck_2109_ == 0)
{
v___x_2104_ = v___x_2101_;
v_isShared_2105_ = v_isSharedCheck_2109_;
goto v_resetjp_2103_;
}
else
{
lean_inc(v_a_2102_);
lean_dec(v___x_2101_);
v___x_2104_ = lean_box(0);
v_isShared_2105_ = v_isSharedCheck_2109_;
goto v_resetjp_2103_;
}
v_resetjp_2103_:
{
lean_object* v___x_2107_; 
if (v_isShared_2105_ == 0)
{
v___x_2107_ = v___x_2104_;
goto v_reusejp_2106_;
}
else
{
lean_object* v_reuseFailAlloc_2108_; 
v_reuseFailAlloc_2108_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2108_, 0, v_a_2102_);
v___x_2107_ = v_reuseFailAlloc_2108_;
goto v_reusejp_2106_;
}
v_reusejp_2106_:
{
return v___x_2107_;
}
}
}
else
{
lean_object* v_a_2110_; lean_object* v___x_2112_; uint8_t v_isShared_2113_; uint8_t v_isSharedCheck_2128_; 
v_a_2110_ = lean_ctor_get(v___x_2101_, 0);
v_isSharedCheck_2128_ = !lean_is_exclusive(v___x_2101_);
if (v_isSharedCheck_2128_ == 0)
{
v___x_2112_ = v___x_2101_;
v_isShared_2113_ = v_isSharedCheck_2128_;
goto v_resetjp_2111_;
}
else
{
lean_inc(v_a_2110_);
lean_dec(v___x_2101_);
v___x_2112_ = lean_box(0);
v_isShared_2113_ = v_isSharedCheck_2128_;
goto v_resetjp_2111_;
}
v_resetjp_2111_:
{
lean_object* v_fst_2114_; lean_object* v_snd_2115_; lean_object* v___x_2117_; uint8_t v_isShared_2118_; uint8_t v_isSharedCheck_2127_; 
v_fst_2114_ = lean_ctor_get(v_a_2110_, 0);
v_snd_2115_ = lean_ctor_get(v_a_2110_, 1);
v_isSharedCheck_2127_ = !lean_is_exclusive(v_a_2110_);
if (v_isSharedCheck_2127_ == 0)
{
v___x_2117_ = v_a_2110_;
v_isShared_2118_ = v_isSharedCheck_2127_;
goto v_resetjp_2116_;
}
else
{
lean_inc(v_snd_2115_);
lean_inc(v_fst_2114_);
lean_dec(v_a_2110_);
v___x_2117_ = lean_box(0);
v_isShared_2118_ = v_isSharedCheck_2127_;
goto v_resetjp_2116_;
}
v_resetjp_2116_:
{
lean_object* v___f_2119_; lean_object* v___x_2120_; lean_object* v___x_2122_; 
v___f_2119_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__15___boxed), 3, 2);
lean_closure_set(v___f_2119_, 0, v_fst_2114_);
lean_closure_set(v___f_2119_, 1, v_fst_2099_);
v___x_2120_ = lp_TensorEngine_PrimCheck_values(v_fst_2087_, v___f_2119_);
if (v_isShared_2118_ == 0)
{
lean_ctor_set(v___x_2117_, 0, v___x_2120_);
v___x_2122_ = v___x_2117_;
goto v_reusejp_2121_;
}
else
{
lean_object* v_reuseFailAlloc_2126_; 
v_reuseFailAlloc_2126_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2126_, 0, v___x_2120_);
lean_ctor_set(v_reuseFailAlloc_2126_, 1, v_snd_2115_);
v___x_2122_ = v_reuseFailAlloc_2126_;
goto v_reusejp_2121_;
}
v_reusejp_2121_:
{
lean_object* v___x_2124_; 
if (v_isShared_2113_ == 0)
{
lean_ctor_set(v___x_2112_, 0, v___x_2122_);
v___x_2124_ = v___x_2112_;
goto v_reusejp_2123_;
}
else
{
lean_object* v_reuseFailAlloc_2125_; 
v_reuseFailAlloc_2125_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2125_, 0, v___x_2122_);
v___x_2124_ = v_reuseFailAlloc_2125_;
goto v_reusejp_2123_;
}
v_reusejp_2123_:
{
return v___x_2124_;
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
lean_object* v___x_2129_; 
v___x_2129_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2129_) == 0)
{
lean_object* v_a_2130_; lean_object* v___x_2132_; uint8_t v_isShared_2133_; uint8_t v_isSharedCheck_2137_; 
v_a_2130_ = lean_ctor_get(v___x_2129_, 0);
v_isSharedCheck_2137_ = !lean_is_exclusive(v___x_2129_);
if (v_isSharedCheck_2137_ == 0)
{
v___x_2132_ = v___x_2129_;
v_isShared_2133_ = v_isSharedCheck_2137_;
goto v_resetjp_2131_;
}
else
{
lean_inc(v_a_2130_);
lean_dec(v___x_2129_);
v___x_2132_ = lean_box(0);
v_isShared_2133_ = v_isSharedCheck_2137_;
goto v_resetjp_2131_;
}
v_resetjp_2131_:
{
lean_object* v___x_2135_; 
if (v_isShared_2133_ == 0)
{
v___x_2135_ = v___x_2132_;
goto v_reusejp_2134_;
}
else
{
lean_object* v_reuseFailAlloc_2136_; 
v_reuseFailAlloc_2136_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2136_, 0, v_a_2130_);
v___x_2135_ = v_reuseFailAlloc_2136_;
goto v_reusejp_2134_;
}
v_reusejp_2134_:
{
return v___x_2135_;
}
}
}
else
{
lean_object* v_a_2138_; lean_object* v_fst_2139_; lean_object* v_snd_2140_; lean_object* v___x_2141_; 
v_a_2138_ = lean_ctor_get(v___x_2129_, 0);
lean_inc(v_a_2138_);
lean_dec_ref_known(v___x_2129_, 1);
v_fst_2139_ = lean_ctor_get(v_a_2138_, 0);
lean_inc_n(v_fst_2139_, 2);
v_snd_2140_ = lean_ctor_get(v_a_2138_, 1);
lean_inc(v_snd_2140_);
lean_dec(v_a_2138_);
v___x_2141_ = lp_TensorEngine_PrimCheck_vector(v_fst_2139_, v_snd_2140_);
if (lean_obj_tag(v___x_2141_) == 0)
{
lean_object* v_a_2142_; lean_object* v___x_2144_; uint8_t v_isShared_2145_; uint8_t v_isSharedCheck_2149_; 
lean_dec(v_fst_2139_);
v_a_2142_ = lean_ctor_get(v___x_2141_, 0);
v_isSharedCheck_2149_ = !lean_is_exclusive(v___x_2141_);
if (v_isSharedCheck_2149_ == 0)
{
v___x_2144_ = v___x_2141_;
v_isShared_2145_ = v_isSharedCheck_2149_;
goto v_resetjp_2143_;
}
else
{
lean_inc(v_a_2142_);
lean_dec(v___x_2141_);
v___x_2144_ = lean_box(0);
v_isShared_2145_ = v_isSharedCheck_2149_;
goto v_resetjp_2143_;
}
v_resetjp_2143_:
{
lean_object* v___x_2147_; 
if (v_isShared_2145_ == 0)
{
v___x_2147_ = v___x_2144_;
goto v_reusejp_2146_;
}
else
{
lean_object* v_reuseFailAlloc_2148_; 
v_reuseFailAlloc_2148_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2148_, 0, v_a_2142_);
v___x_2147_ = v_reuseFailAlloc_2148_;
goto v_reusejp_2146_;
}
v_reusejp_2146_:
{
return v___x_2147_;
}
}
}
else
{
lean_object* v_a_2150_; lean_object* v_fst_2151_; lean_object* v_snd_2152_; lean_object* v___x_2153_; 
v_a_2150_ = lean_ctor_get(v___x_2141_, 0);
lean_inc(v_a_2150_);
lean_dec_ref_known(v___x_2141_, 1);
v_fst_2151_ = lean_ctor_get(v_a_2150_, 0);
lean_inc(v_fst_2151_);
v_snd_2152_ = lean_ctor_get(v_a_2150_, 1);
lean_inc(v_snd_2152_);
lean_dec(v_a_2150_);
lean_inc(v_fst_2139_);
v___x_2153_ = lp_TensorEngine_PrimCheck_vector(v_fst_2139_, v_snd_2152_);
if (lean_obj_tag(v___x_2153_) == 0)
{
lean_object* v_a_2154_; lean_object* v___x_2156_; uint8_t v_isShared_2157_; uint8_t v_isSharedCheck_2161_; 
lean_dec(v_fst_2151_);
lean_dec(v_fst_2139_);
v_a_2154_ = lean_ctor_get(v___x_2153_, 0);
v_isSharedCheck_2161_ = !lean_is_exclusive(v___x_2153_);
if (v_isSharedCheck_2161_ == 0)
{
v___x_2156_ = v___x_2153_;
v_isShared_2157_ = v_isSharedCheck_2161_;
goto v_resetjp_2155_;
}
else
{
lean_inc(v_a_2154_);
lean_dec(v___x_2153_);
v___x_2156_ = lean_box(0);
v_isShared_2157_ = v_isSharedCheck_2161_;
goto v_resetjp_2155_;
}
v_resetjp_2155_:
{
lean_object* v___x_2159_; 
if (v_isShared_2157_ == 0)
{
v___x_2159_ = v___x_2156_;
goto v_reusejp_2158_;
}
else
{
lean_object* v_reuseFailAlloc_2160_; 
v_reuseFailAlloc_2160_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2160_, 0, v_a_2154_);
v___x_2159_ = v_reuseFailAlloc_2160_;
goto v_reusejp_2158_;
}
v_reusejp_2158_:
{
return v___x_2159_;
}
}
}
else
{
lean_object* v_a_2162_; lean_object* v___x_2164_; uint8_t v_isShared_2165_; uint8_t v_isSharedCheck_2180_; 
v_a_2162_ = lean_ctor_get(v___x_2153_, 0);
v_isSharedCheck_2180_ = !lean_is_exclusive(v___x_2153_);
if (v_isSharedCheck_2180_ == 0)
{
v___x_2164_ = v___x_2153_;
v_isShared_2165_ = v_isSharedCheck_2180_;
goto v_resetjp_2163_;
}
else
{
lean_inc(v_a_2162_);
lean_dec(v___x_2153_);
v___x_2164_ = lean_box(0);
v_isShared_2165_ = v_isSharedCheck_2180_;
goto v_resetjp_2163_;
}
v_resetjp_2163_:
{
lean_object* v_fst_2166_; lean_object* v_snd_2167_; lean_object* v___x_2169_; uint8_t v_isShared_2170_; uint8_t v_isSharedCheck_2179_; 
v_fst_2166_ = lean_ctor_get(v_a_2162_, 0);
v_snd_2167_ = lean_ctor_get(v_a_2162_, 1);
v_isSharedCheck_2179_ = !lean_is_exclusive(v_a_2162_);
if (v_isSharedCheck_2179_ == 0)
{
v___x_2169_ = v_a_2162_;
v_isShared_2170_ = v_isSharedCheck_2179_;
goto v_resetjp_2168_;
}
else
{
lean_inc(v_snd_2167_);
lean_inc(v_fst_2166_);
lean_dec(v_a_2162_);
v___x_2169_ = lean_box(0);
v_isShared_2170_ = v_isSharedCheck_2179_;
goto v_resetjp_2168_;
}
v_resetjp_2168_:
{
lean_object* v___f_2171_; lean_object* v___x_2172_; lean_object* v___x_2174_; 
v___f_2171_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__8___boxed), 3, 2);
lean_closure_set(v___f_2171_, 0, v_fst_2151_);
lean_closure_set(v___f_2171_, 1, v_fst_2166_);
v___x_2172_ = lp_TensorEngine_PrimCheck_values(v_fst_2139_, v___f_2171_);
if (v_isShared_2170_ == 0)
{
lean_ctor_set(v___x_2169_, 0, v___x_2172_);
v___x_2174_ = v___x_2169_;
goto v_reusejp_2173_;
}
else
{
lean_object* v_reuseFailAlloc_2178_; 
v_reuseFailAlloc_2178_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2178_, 0, v___x_2172_);
lean_ctor_set(v_reuseFailAlloc_2178_, 1, v_snd_2167_);
v___x_2174_ = v_reuseFailAlloc_2178_;
goto v_reusejp_2173_;
}
v_reusejp_2173_:
{
lean_object* v___x_2176_; 
if (v_isShared_2165_ == 0)
{
lean_ctor_set(v___x_2164_, 0, v___x_2174_);
v___x_2176_ = v___x_2164_;
goto v_reusejp_2175_;
}
else
{
lean_object* v_reuseFailAlloc_2177_; 
v_reuseFailAlloc_2177_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2177_, 0, v___x_2174_);
v___x_2176_ = v_reuseFailAlloc_2177_;
goto v_reusejp_2175_;
}
v_reusejp_2175_:
{
return v___x_2176_;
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
lean_object* v___x_2181_; 
v___x_2181_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2181_) == 0)
{
lean_object* v_a_2182_; lean_object* v___x_2184_; uint8_t v_isShared_2185_; uint8_t v_isSharedCheck_2189_; 
v_a_2182_ = lean_ctor_get(v___x_2181_, 0);
v_isSharedCheck_2189_ = !lean_is_exclusive(v___x_2181_);
if (v_isSharedCheck_2189_ == 0)
{
v___x_2184_ = v___x_2181_;
v_isShared_2185_ = v_isSharedCheck_2189_;
goto v_resetjp_2183_;
}
else
{
lean_inc(v_a_2182_);
lean_dec(v___x_2181_);
v___x_2184_ = lean_box(0);
v_isShared_2185_ = v_isSharedCheck_2189_;
goto v_resetjp_2183_;
}
v_resetjp_2183_:
{
lean_object* v___x_2187_; 
if (v_isShared_2185_ == 0)
{
v___x_2187_ = v___x_2184_;
goto v_reusejp_2186_;
}
else
{
lean_object* v_reuseFailAlloc_2188_; 
v_reuseFailAlloc_2188_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2188_, 0, v_a_2182_);
v___x_2187_ = v_reuseFailAlloc_2188_;
goto v_reusejp_2186_;
}
v_reusejp_2186_:
{
return v___x_2187_;
}
}
}
else
{
lean_object* v_a_2190_; lean_object* v_fst_2191_; lean_object* v_snd_2192_; lean_object* v___x_2193_; 
v_a_2190_ = lean_ctor_get(v___x_2181_, 0);
lean_inc(v_a_2190_);
lean_dec_ref_known(v___x_2181_, 1);
v_fst_2191_ = lean_ctor_get(v_a_2190_, 0);
lean_inc(v_fst_2191_);
v_snd_2192_ = lean_ctor_get(v_a_2190_, 1);
lean_inc(v_snd_2192_);
lean_dec(v_a_2190_);
v___x_2193_ = lp_TensorEngine_PrimCheck_float(v_snd_2192_);
if (lean_obj_tag(v___x_2193_) == 0)
{
lean_object* v_a_2194_; lean_object* v___x_2196_; uint8_t v_isShared_2197_; uint8_t v_isSharedCheck_2201_; 
lean_dec(v_fst_2191_);
v_a_2194_ = lean_ctor_get(v___x_2193_, 0);
v_isSharedCheck_2201_ = !lean_is_exclusive(v___x_2193_);
if (v_isSharedCheck_2201_ == 0)
{
v___x_2196_ = v___x_2193_;
v_isShared_2197_ = v_isSharedCheck_2201_;
goto v_resetjp_2195_;
}
else
{
lean_inc(v_a_2194_);
lean_dec(v___x_2193_);
v___x_2196_ = lean_box(0);
v_isShared_2197_ = v_isSharedCheck_2201_;
goto v_resetjp_2195_;
}
v_resetjp_2195_:
{
lean_object* v___x_2199_; 
if (v_isShared_2197_ == 0)
{
v___x_2199_ = v___x_2196_;
goto v_reusejp_2198_;
}
else
{
lean_object* v_reuseFailAlloc_2200_; 
v_reuseFailAlloc_2200_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2200_, 0, v_a_2194_);
v___x_2199_ = v_reuseFailAlloc_2200_;
goto v_reusejp_2198_;
}
v_reusejp_2198_:
{
return v___x_2199_;
}
}
}
else
{
lean_object* v_a_2202_; lean_object* v_fst_2203_; lean_object* v_snd_2204_; lean_object* v___x_2205_; 
v_a_2202_ = lean_ctor_get(v___x_2193_, 0);
lean_inc(v_a_2202_);
lean_dec_ref_known(v___x_2193_, 1);
v_fst_2203_ = lean_ctor_get(v_a_2202_, 0);
lean_inc(v_fst_2203_);
v_snd_2204_ = lean_ctor_get(v_a_2202_, 1);
lean_inc(v_snd_2204_);
lean_dec(v_a_2202_);
lean_inc(v_fst_2191_);
v___x_2205_ = lp_TensorEngine_PrimCheck_vector(v_fst_2191_, v_snd_2204_);
if (lean_obj_tag(v___x_2205_) == 0)
{
lean_object* v_a_2206_; lean_object* v___x_2208_; uint8_t v_isShared_2209_; uint8_t v_isSharedCheck_2213_; 
lean_dec(v_fst_2203_);
lean_dec(v_fst_2191_);
v_a_2206_ = lean_ctor_get(v___x_2205_, 0);
v_isSharedCheck_2213_ = !lean_is_exclusive(v___x_2205_);
if (v_isSharedCheck_2213_ == 0)
{
v___x_2208_ = v___x_2205_;
v_isShared_2209_ = v_isSharedCheck_2213_;
goto v_resetjp_2207_;
}
else
{
lean_inc(v_a_2206_);
lean_dec(v___x_2205_);
v___x_2208_ = lean_box(0);
v_isShared_2209_ = v_isSharedCheck_2213_;
goto v_resetjp_2207_;
}
v_resetjp_2207_:
{
lean_object* v___x_2211_; 
if (v_isShared_2209_ == 0)
{
v___x_2211_ = v___x_2208_;
goto v_reusejp_2210_;
}
else
{
lean_object* v_reuseFailAlloc_2212_; 
v_reuseFailAlloc_2212_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2212_, 0, v_a_2206_);
v___x_2211_ = v_reuseFailAlloc_2212_;
goto v_reusejp_2210_;
}
v_reusejp_2210_:
{
return v___x_2211_;
}
}
}
else
{
lean_object* v_a_2214_; lean_object* v___x_2216_; uint8_t v_isShared_2217_; uint8_t v_isSharedCheck_2232_; 
v_a_2214_ = lean_ctor_get(v___x_2205_, 0);
v_isSharedCheck_2232_ = !lean_is_exclusive(v___x_2205_);
if (v_isSharedCheck_2232_ == 0)
{
v___x_2216_ = v___x_2205_;
v_isShared_2217_ = v_isSharedCheck_2232_;
goto v_resetjp_2215_;
}
else
{
lean_inc(v_a_2214_);
lean_dec(v___x_2205_);
v___x_2216_ = lean_box(0);
v_isShared_2217_ = v_isSharedCheck_2232_;
goto v_resetjp_2215_;
}
v_resetjp_2215_:
{
lean_object* v_fst_2218_; lean_object* v_snd_2219_; lean_object* v___x_2221_; uint8_t v_isShared_2222_; uint8_t v_isSharedCheck_2231_; 
v_fst_2218_ = lean_ctor_get(v_a_2214_, 0);
v_snd_2219_ = lean_ctor_get(v_a_2214_, 1);
v_isSharedCheck_2231_ = !lean_is_exclusive(v_a_2214_);
if (v_isSharedCheck_2231_ == 0)
{
v___x_2221_ = v_a_2214_;
v_isShared_2222_ = v_isSharedCheck_2231_;
goto v_resetjp_2220_;
}
else
{
lean_inc(v_snd_2219_);
lean_inc(v_fst_2218_);
lean_dec(v_a_2214_);
v___x_2221_ = lean_box(0);
v_isShared_2222_ = v_isSharedCheck_2231_;
goto v_resetjp_2220_;
}
v_resetjp_2220_:
{
lean_object* v___f_2223_; lean_object* v___x_2224_; lean_object* v___x_2226_; 
v___f_2223_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__17___boxed), 3, 2);
lean_closure_set(v___f_2223_, 0, v_fst_2218_);
lean_closure_set(v___f_2223_, 1, v_fst_2203_);
v___x_2224_ = lp_TensorEngine_PrimCheck_values(v_fst_2191_, v___f_2223_);
if (v_isShared_2222_ == 0)
{
lean_ctor_set(v___x_2221_, 0, v___x_2224_);
v___x_2226_ = v___x_2221_;
goto v_reusejp_2225_;
}
else
{
lean_object* v_reuseFailAlloc_2230_; 
v_reuseFailAlloc_2230_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2230_, 0, v___x_2224_);
lean_ctor_set(v_reuseFailAlloc_2230_, 1, v_snd_2219_);
v___x_2226_ = v_reuseFailAlloc_2230_;
goto v_reusejp_2225_;
}
v_reusejp_2225_:
{
lean_object* v___x_2228_; 
if (v_isShared_2217_ == 0)
{
lean_ctor_set(v___x_2216_, 0, v___x_2226_);
v___x_2228_ = v___x_2216_;
goto v_reusejp_2227_;
}
else
{
lean_object* v_reuseFailAlloc_2229_; 
v_reuseFailAlloc_2229_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2229_, 0, v___x_2226_);
v___x_2228_ = v_reuseFailAlloc_2229_;
goto v_reusejp_2227_;
}
v_reusejp_2227_:
{
return v___x_2228_;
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
lean_object* v___x_2233_; 
v___x_2233_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2233_) == 0)
{
lean_object* v_a_2234_; lean_object* v___x_2236_; uint8_t v_isShared_2237_; uint8_t v_isSharedCheck_2241_; 
v_a_2234_ = lean_ctor_get(v___x_2233_, 0);
v_isSharedCheck_2241_ = !lean_is_exclusive(v___x_2233_);
if (v_isSharedCheck_2241_ == 0)
{
v___x_2236_ = v___x_2233_;
v_isShared_2237_ = v_isSharedCheck_2241_;
goto v_resetjp_2235_;
}
else
{
lean_inc(v_a_2234_);
lean_dec(v___x_2233_);
v___x_2236_ = lean_box(0);
v_isShared_2237_ = v_isSharedCheck_2241_;
goto v_resetjp_2235_;
}
v_resetjp_2235_:
{
lean_object* v___x_2239_; 
if (v_isShared_2237_ == 0)
{
v___x_2239_ = v___x_2236_;
goto v_reusejp_2238_;
}
else
{
lean_object* v_reuseFailAlloc_2240_; 
v_reuseFailAlloc_2240_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2240_, 0, v_a_2234_);
v___x_2239_ = v_reuseFailAlloc_2240_;
goto v_reusejp_2238_;
}
v_reusejp_2238_:
{
return v___x_2239_;
}
}
}
else
{
lean_object* v_a_2242_; lean_object* v_fst_2243_; lean_object* v_snd_2244_; lean_object* v___x_2245_; 
v_a_2242_ = lean_ctor_get(v___x_2233_, 0);
lean_inc(v_a_2242_);
lean_dec_ref_known(v___x_2233_, 1);
v_fst_2243_ = lean_ctor_get(v_a_2242_, 0);
lean_inc_n(v_fst_2243_, 2);
v_snd_2244_ = lean_ctor_get(v_a_2242_, 1);
lean_inc(v_snd_2244_);
lean_dec(v_a_2242_);
v___x_2245_ = lp_TensorEngine_PrimCheck_vector(v_fst_2243_, v_snd_2244_);
if (lean_obj_tag(v___x_2245_) == 0)
{
lean_object* v_a_2246_; lean_object* v___x_2248_; uint8_t v_isShared_2249_; uint8_t v_isSharedCheck_2253_; 
lean_dec(v_fst_2243_);
v_a_2246_ = lean_ctor_get(v___x_2245_, 0);
v_isSharedCheck_2253_ = !lean_is_exclusive(v___x_2245_);
if (v_isSharedCheck_2253_ == 0)
{
v___x_2248_ = v___x_2245_;
v_isShared_2249_ = v_isSharedCheck_2253_;
goto v_resetjp_2247_;
}
else
{
lean_inc(v_a_2246_);
lean_dec(v___x_2245_);
v___x_2248_ = lean_box(0);
v_isShared_2249_ = v_isSharedCheck_2253_;
goto v_resetjp_2247_;
}
v_resetjp_2247_:
{
lean_object* v___x_2251_; 
if (v_isShared_2249_ == 0)
{
v___x_2251_ = v___x_2248_;
goto v_reusejp_2250_;
}
else
{
lean_object* v_reuseFailAlloc_2252_; 
v_reuseFailAlloc_2252_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2252_, 0, v_a_2246_);
v___x_2251_ = v_reuseFailAlloc_2252_;
goto v_reusejp_2250_;
}
v_reusejp_2250_:
{
return v___x_2251_;
}
}
}
else
{
lean_object* v_a_2254_; lean_object* v_fst_2255_; lean_object* v_snd_2256_; lean_object* v___x_2257_; 
v_a_2254_ = lean_ctor_get(v___x_2245_, 0);
lean_inc(v_a_2254_);
lean_dec_ref_known(v___x_2245_, 1);
v_fst_2255_ = lean_ctor_get(v_a_2254_, 0);
lean_inc(v_fst_2255_);
v_snd_2256_ = lean_ctor_get(v_a_2254_, 1);
lean_inc(v_snd_2256_);
lean_dec(v_a_2254_);
lean_inc(v_fst_2243_);
v___x_2257_ = lp_TensorEngine_PrimCheck_vector(v_fst_2243_, v_snd_2256_);
if (lean_obj_tag(v___x_2257_) == 0)
{
lean_object* v_a_2258_; lean_object* v___x_2260_; uint8_t v_isShared_2261_; uint8_t v_isSharedCheck_2265_; 
lean_dec(v_fst_2255_);
lean_dec(v_fst_2243_);
v_a_2258_ = lean_ctor_get(v___x_2257_, 0);
v_isSharedCheck_2265_ = !lean_is_exclusive(v___x_2257_);
if (v_isSharedCheck_2265_ == 0)
{
v___x_2260_ = v___x_2257_;
v_isShared_2261_ = v_isSharedCheck_2265_;
goto v_resetjp_2259_;
}
else
{
lean_inc(v_a_2258_);
lean_dec(v___x_2257_);
v___x_2260_ = lean_box(0);
v_isShared_2261_ = v_isSharedCheck_2265_;
goto v_resetjp_2259_;
}
v_resetjp_2259_:
{
lean_object* v___x_2263_; 
if (v_isShared_2261_ == 0)
{
v___x_2263_ = v___x_2260_;
goto v_reusejp_2262_;
}
else
{
lean_object* v_reuseFailAlloc_2264_; 
v_reuseFailAlloc_2264_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2264_, 0, v_a_2258_);
v___x_2263_ = v_reuseFailAlloc_2264_;
goto v_reusejp_2262_;
}
v_reusejp_2262_:
{
return v___x_2263_;
}
}
}
else
{
lean_object* v_a_2266_; lean_object* v___x_2268_; uint8_t v_isShared_2269_; uint8_t v_isSharedCheck_2284_; 
v_a_2266_ = lean_ctor_get(v___x_2257_, 0);
v_isSharedCheck_2284_ = !lean_is_exclusive(v___x_2257_);
if (v_isSharedCheck_2284_ == 0)
{
v___x_2268_ = v___x_2257_;
v_isShared_2269_ = v_isSharedCheck_2284_;
goto v_resetjp_2267_;
}
else
{
lean_inc(v_a_2266_);
lean_dec(v___x_2257_);
v___x_2268_ = lean_box(0);
v_isShared_2269_ = v_isSharedCheck_2284_;
goto v_resetjp_2267_;
}
v_resetjp_2267_:
{
lean_object* v_fst_2270_; lean_object* v_snd_2271_; lean_object* v___x_2273_; uint8_t v_isShared_2274_; uint8_t v_isSharedCheck_2283_; 
v_fst_2270_ = lean_ctor_get(v_a_2266_, 0);
v_snd_2271_ = lean_ctor_get(v_a_2266_, 1);
v_isSharedCheck_2283_ = !lean_is_exclusive(v_a_2266_);
if (v_isSharedCheck_2283_ == 0)
{
v___x_2273_ = v_a_2266_;
v_isShared_2274_ = v_isSharedCheck_2283_;
goto v_resetjp_2272_;
}
else
{
lean_inc(v_snd_2271_);
lean_inc(v_fst_2270_);
lean_dec(v_a_2266_);
v___x_2273_ = lean_box(0);
v_isShared_2274_ = v_isSharedCheck_2283_;
goto v_resetjp_2272_;
}
v_resetjp_2272_:
{
lean_object* v___f_2275_; lean_object* v___x_2276_; lean_object* v___x_2278_; 
v___f_2275_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__8___boxed), 3, 2);
lean_closure_set(v___f_2275_, 0, v_fst_2255_);
lean_closure_set(v___f_2275_, 1, v_fst_2270_);
v___x_2276_ = lp_TensorEngine_PrimCheck_values(v_fst_2243_, v___f_2275_);
if (v_isShared_2274_ == 0)
{
lean_ctor_set(v___x_2273_, 0, v___x_2276_);
v___x_2278_ = v___x_2273_;
goto v_reusejp_2277_;
}
else
{
lean_object* v_reuseFailAlloc_2282_; 
v_reuseFailAlloc_2282_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2282_, 0, v___x_2276_);
lean_ctor_set(v_reuseFailAlloc_2282_, 1, v_snd_2271_);
v___x_2278_ = v_reuseFailAlloc_2282_;
goto v_reusejp_2277_;
}
v_reusejp_2277_:
{
lean_object* v___x_2280_; 
if (v_isShared_2269_ == 0)
{
lean_ctor_set(v___x_2268_, 0, v___x_2278_);
v___x_2280_ = v___x_2268_;
goto v_reusejp_2279_;
}
else
{
lean_object* v_reuseFailAlloc_2281_; 
v_reuseFailAlloc_2281_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2281_, 0, v___x_2278_);
v___x_2280_ = v_reuseFailAlloc_2281_;
goto v_reusejp_2279_;
}
v_reusejp_2279_:
{
return v___x_2280_;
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
lean_object* v___x_2285_; 
v___x_2285_ = lp_TensorEngine_PrimCheck_nat(v_a_1199_);
if (lean_obj_tag(v___x_2285_) == 0)
{
lean_object* v_a_2286_; lean_object* v___x_2288_; uint8_t v_isShared_2289_; uint8_t v_isSharedCheck_2293_; 
v_a_2286_ = lean_ctor_get(v___x_2285_, 0);
v_isSharedCheck_2293_ = !lean_is_exclusive(v___x_2285_);
if (v_isSharedCheck_2293_ == 0)
{
v___x_2288_ = v___x_2285_;
v_isShared_2289_ = v_isSharedCheck_2293_;
goto v_resetjp_2287_;
}
else
{
lean_inc(v_a_2286_);
lean_dec(v___x_2285_);
v___x_2288_ = lean_box(0);
v_isShared_2289_ = v_isSharedCheck_2293_;
goto v_resetjp_2287_;
}
v_resetjp_2287_:
{
lean_object* v___x_2291_; 
if (v_isShared_2289_ == 0)
{
v___x_2291_ = v___x_2288_;
goto v_reusejp_2290_;
}
else
{
lean_object* v_reuseFailAlloc_2292_; 
v_reuseFailAlloc_2292_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2292_, 0, v_a_2286_);
v___x_2291_ = v_reuseFailAlloc_2292_;
goto v_reusejp_2290_;
}
v_reusejp_2290_:
{
return v___x_2291_;
}
}
}
else
{
lean_object* v_a_2294_; lean_object* v_fst_2295_; lean_object* v_snd_2296_; lean_object* v___x_2297_; 
v_a_2294_ = lean_ctor_get(v___x_2285_, 0);
lean_inc(v_a_2294_);
lean_dec_ref_known(v___x_2285_, 1);
v_fst_2295_ = lean_ctor_get(v_a_2294_, 0);
lean_inc_n(v_fst_2295_, 2);
v_snd_2296_ = lean_ctor_get(v_a_2294_, 1);
lean_inc(v_snd_2296_);
lean_dec(v_a_2294_);
v___x_2297_ = lp_TensorEngine_PrimCheck_vector(v_fst_2295_, v_snd_2296_);
if (lean_obj_tag(v___x_2297_) == 0)
{
lean_object* v_a_2298_; lean_object* v___x_2300_; uint8_t v_isShared_2301_; uint8_t v_isSharedCheck_2305_; 
lean_dec(v_fst_2295_);
v_a_2298_ = lean_ctor_get(v___x_2297_, 0);
v_isSharedCheck_2305_ = !lean_is_exclusive(v___x_2297_);
if (v_isSharedCheck_2305_ == 0)
{
v___x_2300_ = v___x_2297_;
v_isShared_2301_ = v_isSharedCheck_2305_;
goto v_resetjp_2299_;
}
else
{
lean_inc(v_a_2298_);
lean_dec(v___x_2297_);
v___x_2300_ = lean_box(0);
v_isShared_2301_ = v_isSharedCheck_2305_;
goto v_resetjp_2299_;
}
v_resetjp_2299_:
{
lean_object* v___x_2303_; 
if (v_isShared_2301_ == 0)
{
v___x_2303_ = v___x_2300_;
goto v_reusejp_2302_;
}
else
{
lean_object* v_reuseFailAlloc_2304_; 
v_reuseFailAlloc_2304_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2304_, 0, v_a_2298_);
v___x_2303_ = v_reuseFailAlloc_2304_;
goto v_reusejp_2302_;
}
v_reusejp_2302_:
{
return v___x_2303_;
}
}
}
else
{
lean_object* v_a_2306_; lean_object* v_fst_2307_; lean_object* v_snd_2308_; lean_object* v___x_2309_; 
v_a_2306_ = lean_ctor_get(v___x_2297_, 0);
lean_inc(v_a_2306_);
lean_dec_ref_known(v___x_2297_, 1);
v_fst_2307_ = lean_ctor_get(v_a_2306_, 0);
lean_inc(v_fst_2307_);
v_snd_2308_ = lean_ctor_get(v_a_2306_, 1);
lean_inc(v_snd_2308_);
lean_dec(v_a_2306_);
lean_inc(v_fst_2295_);
v___x_2309_ = lp_TensorEngine_PrimCheck_vector(v_fst_2295_, v_snd_2308_);
if (lean_obj_tag(v___x_2309_) == 0)
{
lean_object* v_a_2310_; lean_object* v___x_2312_; uint8_t v_isShared_2313_; uint8_t v_isSharedCheck_2317_; 
lean_dec(v_fst_2307_);
lean_dec(v_fst_2295_);
v_a_2310_ = lean_ctor_get(v___x_2309_, 0);
v_isSharedCheck_2317_ = !lean_is_exclusive(v___x_2309_);
if (v_isSharedCheck_2317_ == 0)
{
v___x_2312_ = v___x_2309_;
v_isShared_2313_ = v_isSharedCheck_2317_;
goto v_resetjp_2311_;
}
else
{
lean_inc(v_a_2310_);
lean_dec(v___x_2309_);
v___x_2312_ = lean_box(0);
v_isShared_2313_ = v_isSharedCheck_2317_;
goto v_resetjp_2311_;
}
v_resetjp_2311_:
{
lean_object* v___x_2315_; 
if (v_isShared_2313_ == 0)
{
v___x_2315_ = v___x_2312_;
goto v_reusejp_2314_;
}
else
{
lean_object* v_reuseFailAlloc_2316_; 
v_reuseFailAlloc_2316_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2316_, 0, v_a_2310_);
v___x_2315_ = v_reuseFailAlloc_2316_;
goto v_reusejp_2314_;
}
v_reusejp_2314_:
{
return v___x_2315_;
}
}
}
else
{
lean_object* v_a_2318_; lean_object* v___x_2320_; uint8_t v_isShared_2321_; uint8_t v_isSharedCheck_2336_; 
v_a_2318_ = lean_ctor_get(v___x_2309_, 0);
v_isSharedCheck_2336_ = !lean_is_exclusive(v___x_2309_);
if (v_isSharedCheck_2336_ == 0)
{
v___x_2320_ = v___x_2309_;
v_isShared_2321_ = v_isSharedCheck_2336_;
goto v_resetjp_2319_;
}
else
{
lean_inc(v_a_2318_);
lean_dec(v___x_2309_);
v___x_2320_ = lean_box(0);
v_isShared_2321_ = v_isSharedCheck_2336_;
goto v_resetjp_2319_;
}
v_resetjp_2319_:
{
lean_object* v_fst_2322_; lean_object* v_snd_2323_; lean_object* v___x_2325_; uint8_t v_isShared_2326_; uint8_t v_isSharedCheck_2335_; 
v_fst_2322_ = lean_ctor_get(v_a_2318_, 0);
v_snd_2323_ = lean_ctor_get(v_a_2318_, 1);
v_isSharedCheck_2335_ = !lean_is_exclusive(v_a_2318_);
if (v_isSharedCheck_2335_ == 0)
{
v___x_2325_ = v_a_2318_;
v_isShared_2326_ = v_isSharedCheck_2335_;
goto v_resetjp_2324_;
}
else
{
lean_inc(v_snd_2323_);
lean_inc(v_fst_2322_);
lean_dec(v_a_2318_);
v___x_2325_ = lean_box(0);
v_isShared_2326_ = v_isSharedCheck_2335_;
goto v_resetjp_2324_;
}
v_resetjp_2324_:
{
lean_object* v___f_2327_; lean_object* v___x_2328_; lean_object* v___x_2330_; 
v___f_2327_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__18___boxed), 3, 2);
lean_closure_set(v___f_2327_, 0, v_fst_2307_);
lean_closure_set(v___f_2327_, 1, v_fst_2322_);
v___x_2328_ = lp_TensorEngine_PrimCheck_values(v_fst_2295_, v___f_2327_);
if (v_isShared_2326_ == 0)
{
lean_ctor_set(v___x_2325_, 0, v___x_2328_);
v___x_2330_ = v___x_2325_;
goto v_reusejp_2329_;
}
else
{
lean_object* v_reuseFailAlloc_2334_; 
v_reuseFailAlloc_2334_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2334_, 0, v___x_2328_);
lean_ctor_set(v_reuseFailAlloc_2334_, 1, v_snd_2323_);
v___x_2330_ = v_reuseFailAlloc_2334_;
goto v_reusejp_2329_;
}
v_reusejp_2329_:
{
lean_object* v___x_2332_; 
if (v_isShared_2321_ == 0)
{
lean_ctor_set(v___x_2320_, 0, v___x_2330_);
v___x_2332_ = v___x_2320_;
goto v_reusejp_2331_;
}
else
{
lean_object* v_reuseFailAlloc_2333_; 
v_reuseFailAlloc_2333_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2333_, 0, v___x_2330_);
v___x_2332_ = v_reuseFailAlloc_2333_;
goto v_reusejp_2331_;
}
v_reusejp_2331_:
{
return v___x_2332_;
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
lean_object* v___x_2337_; 
v___x_2337_ = lp_TensorEngine_PrimCheck_token(v_a_1199_);
if (lean_obj_tag(v___x_2337_) == 0)
{
lean_object* v_a_2338_; lean_object* v___x_2340_; uint8_t v_isShared_2341_; uint8_t v_isSharedCheck_2345_; 
v_a_2338_ = lean_ctor_get(v___x_2337_, 0);
v_isSharedCheck_2345_ = !lean_is_exclusive(v___x_2337_);
if (v_isSharedCheck_2345_ == 0)
{
v___x_2340_ = v___x_2337_;
v_isShared_2341_ = v_isSharedCheck_2345_;
goto v_resetjp_2339_;
}
else
{
lean_inc(v_a_2338_);
lean_dec(v___x_2337_);
v___x_2340_ = lean_box(0);
v_isShared_2341_ = v_isSharedCheck_2345_;
goto v_resetjp_2339_;
}
v_resetjp_2339_:
{
lean_object* v___x_2343_; 
if (v_isShared_2341_ == 0)
{
v___x_2343_ = v___x_2340_;
goto v_reusejp_2342_;
}
else
{
lean_object* v_reuseFailAlloc_2344_; 
v_reuseFailAlloc_2344_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2344_, 0, v_a_2338_);
v___x_2343_ = v_reuseFailAlloc_2344_;
goto v_reusejp_2342_;
}
v_reusejp_2342_:
{
return v___x_2343_;
}
}
}
else
{
lean_object* v_a_2346_; lean_object* v_fst_2347_; lean_object* v_snd_2348_; lean_object* v___x_2349_; 
v_a_2346_ = lean_ctor_get(v___x_2337_, 0);
lean_inc(v_a_2346_);
lean_dec_ref_known(v___x_2337_, 1);
v_fst_2347_ = lean_ctor_get(v_a_2346_, 0);
lean_inc(v_fst_2347_);
v_snd_2348_ = lean_ctor_get(v_a_2346_, 1);
lean_inc(v_snd_2348_);
lean_dec(v_a_2346_);
v___x_2349_ = lp_TensorEngine_PrimCheck_nat(v_snd_2348_);
if (lean_obj_tag(v___x_2349_) == 0)
{
lean_object* v_a_2350_; lean_object* v___x_2352_; uint8_t v_isShared_2353_; uint8_t v_isSharedCheck_2357_; 
lean_dec(v_fst_2347_);
v_a_2350_ = lean_ctor_get(v___x_2349_, 0);
v_isSharedCheck_2357_ = !lean_is_exclusive(v___x_2349_);
if (v_isSharedCheck_2357_ == 0)
{
v___x_2352_ = v___x_2349_;
v_isShared_2353_ = v_isSharedCheck_2357_;
goto v_resetjp_2351_;
}
else
{
lean_inc(v_a_2350_);
lean_dec(v___x_2349_);
v___x_2352_ = lean_box(0);
v_isShared_2353_ = v_isSharedCheck_2357_;
goto v_resetjp_2351_;
}
v_resetjp_2351_:
{
lean_object* v___x_2355_; 
if (v_isShared_2353_ == 0)
{
v___x_2355_ = v___x_2352_;
goto v_reusejp_2354_;
}
else
{
lean_object* v_reuseFailAlloc_2356_; 
v_reuseFailAlloc_2356_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2356_, 0, v_a_2350_);
v___x_2355_ = v_reuseFailAlloc_2356_;
goto v_reusejp_2354_;
}
v_reusejp_2354_:
{
return v___x_2355_;
}
}
}
else
{
lean_object* v_a_2358_; lean_object* v_fst_2359_; lean_object* v_snd_2360_; lean_object* v___x_2361_; 
v_a_2358_ = lean_ctor_get(v___x_2349_, 0);
lean_inc(v_a_2358_);
lean_dec_ref_known(v___x_2349_, 1);
v_fst_2359_ = lean_ctor_get(v_a_2358_, 0);
lean_inc_n(v_fst_2359_, 2);
v_snd_2360_ = lean_ctor_get(v_a_2358_, 1);
lean_inc(v_snd_2360_);
lean_dec(v_a_2358_);
v___x_2361_ = lp_TensorEngine_PrimCheck_vector(v_fst_2359_, v_snd_2360_);
if (lean_obj_tag(v___x_2361_) == 0)
{
lean_object* v_a_2362_; lean_object* v___x_2364_; uint8_t v_isShared_2365_; uint8_t v_isSharedCheck_2369_; 
lean_dec(v_fst_2359_);
lean_dec(v_fst_2347_);
v_a_2362_ = lean_ctor_get(v___x_2361_, 0);
v_isSharedCheck_2369_ = !lean_is_exclusive(v___x_2361_);
if (v_isSharedCheck_2369_ == 0)
{
v___x_2364_ = v___x_2361_;
v_isShared_2365_ = v_isSharedCheck_2369_;
goto v_resetjp_2363_;
}
else
{
lean_inc(v_a_2362_);
lean_dec(v___x_2361_);
v___x_2364_ = lean_box(0);
v_isShared_2365_ = v_isSharedCheck_2369_;
goto v_resetjp_2363_;
}
v_resetjp_2363_:
{
lean_object* v___x_2367_; 
if (v_isShared_2365_ == 0)
{
v___x_2367_ = v___x_2364_;
goto v_reusejp_2366_;
}
else
{
lean_object* v_reuseFailAlloc_2368_; 
v_reuseFailAlloc_2368_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2368_, 0, v_a_2362_);
v___x_2367_ = v_reuseFailAlloc_2368_;
goto v_reusejp_2366_;
}
v_reusejp_2366_:
{
return v___x_2367_;
}
}
}
else
{
lean_object* v_a_2370_; lean_object* v_fst_2371_; lean_object* v_snd_2372_; lean_object* v___x_2373_; 
v_a_2370_ = lean_ctor_get(v___x_2361_, 0);
lean_inc(v_a_2370_);
lean_dec_ref_known(v___x_2361_, 1);
v_fst_2371_ = lean_ctor_get(v_a_2370_, 0);
lean_inc(v_fst_2371_);
v_snd_2372_ = lean_ctor_get(v_a_2370_, 1);
lean_inc(v_snd_2372_);
lean_dec(v_a_2370_);
lean_inc(v_fst_2359_);
v___x_2373_ = lp_TensorEngine_PrimCheck_vector(v_fst_2359_, v_snd_2372_);
if (lean_obj_tag(v___x_2373_) == 0)
{
lean_object* v_a_2374_; lean_object* v___x_2376_; uint8_t v_isShared_2377_; uint8_t v_isSharedCheck_2381_; 
lean_dec(v_fst_2371_);
lean_dec(v_fst_2359_);
lean_dec(v_fst_2347_);
v_a_2374_ = lean_ctor_get(v___x_2373_, 0);
v_isSharedCheck_2381_ = !lean_is_exclusive(v___x_2373_);
if (v_isSharedCheck_2381_ == 0)
{
v___x_2376_ = v___x_2373_;
v_isShared_2377_ = v_isSharedCheck_2381_;
goto v_resetjp_2375_;
}
else
{
lean_inc(v_a_2374_);
lean_dec(v___x_2373_);
v___x_2376_ = lean_box(0);
v_isShared_2377_ = v_isSharedCheck_2381_;
goto v_resetjp_2375_;
}
v_resetjp_2375_:
{
lean_object* v___x_2379_; 
if (v_isShared_2377_ == 0)
{
v___x_2379_ = v___x_2376_;
goto v_reusejp_2378_;
}
else
{
lean_object* v_reuseFailAlloc_2380_; 
v_reuseFailAlloc_2380_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2380_, 0, v_a_2374_);
v___x_2379_ = v_reuseFailAlloc_2380_;
goto v_reusejp_2378_;
}
v_reusejp_2378_:
{
return v___x_2379_;
}
}
}
else
{
lean_object* v_a_2382_; lean_object* v_fst_2383_; lean_object* v_snd_2384_; lean_object* v___x_2385_; lean_object* v___x_2386_; lean_object* v___x_2387_; 
v_a_2382_ = lean_ctor_get(v___x_2373_, 0);
lean_inc(v_a_2382_);
lean_dec_ref_known(v___x_2373_, 1);
v_fst_2383_ = lean_ctor_get(v_a_2382_, 0);
lean_inc(v_fst_2383_);
v_snd_2384_ = lean_ctor_get(v_a_2382_, 1);
lean_inc(v_snd_2384_);
lean_dec(v_a_2382_);
v___x_2385_ = l_List_finRange(v_fst_2359_);
v___x_2386_ = lean_box(0);
v___x_2387_ = lp_TensorEngine_List_mapM_loop___at___00run_spec__19(v_fst_2371_, v_fst_2383_, v_fst_2347_, v___x_2385_, v___x_2386_, v_snd_2384_);
lean_dec(v_fst_2347_);
return v___x_2387_;
}
}
}
}
}
}
else
{
lean_object* v___x_2388_; 
v___x_2388_ = lp_TensorEngine_PrimCheck_token(v_a_1199_);
if (lean_obj_tag(v___x_2388_) == 0)
{
lean_object* v_a_2389_; lean_object* v___x_2391_; uint8_t v_isShared_2392_; uint8_t v_isSharedCheck_2396_; 
v_a_2389_ = lean_ctor_get(v___x_2388_, 0);
v_isSharedCheck_2396_ = !lean_is_exclusive(v___x_2388_);
if (v_isSharedCheck_2396_ == 0)
{
v___x_2391_ = v___x_2388_;
v_isShared_2392_ = v_isSharedCheck_2396_;
goto v_resetjp_2390_;
}
else
{
lean_inc(v_a_2389_);
lean_dec(v___x_2388_);
v___x_2391_ = lean_box(0);
v_isShared_2392_ = v_isSharedCheck_2396_;
goto v_resetjp_2390_;
}
v_resetjp_2390_:
{
lean_object* v___x_2394_; 
if (v_isShared_2392_ == 0)
{
v___x_2394_ = v___x_2391_;
goto v_reusejp_2393_;
}
else
{
lean_object* v_reuseFailAlloc_2395_; 
v_reuseFailAlloc_2395_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2395_, 0, v_a_2389_);
v___x_2394_ = v_reuseFailAlloc_2395_;
goto v_reusejp_2393_;
}
v_reusejp_2393_:
{
return v___x_2394_;
}
}
}
else
{
lean_object* v_a_2397_; lean_object* v_fst_2398_; lean_object* v_snd_2399_; lean_object* v___x_2400_; 
v_a_2397_ = lean_ctor_get(v___x_2388_, 0);
lean_inc(v_a_2397_);
lean_dec_ref_known(v___x_2388_, 1);
v_fst_2398_ = lean_ctor_get(v_a_2397_, 0);
lean_inc(v_fst_2398_);
v_snd_2399_ = lean_ctor_get(v_a_2397_, 1);
lean_inc(v_snd_2399_);
lean_dec(v_a_2397_);
v___x_2400_ = lp_TensorEngine_PrimCheck_nat(v_snd_2399_);
if (lean_obj_tag(v___x_2400_) == 0)
{
lean_object* v_a_2401_; lean_object* v___x_2403_; uint8_t v_isShared_2404_; uint8_t v_isSharedCheck_2408_; 
lean_dec(v_fst_2398_);
v_a_2401_ = lean_ctor_get(v___x_2400_, 0);
v_isSharedCheck_2408_ = !lean_is_exclusive(v___x_2400_);
if (v_isSharedCheck_2408_ == 0)
{
v___x_2403_ = v___x_2400_;
v_isShared_2404_ = v_isSharedCheck_2408_;
goto v_resetjp_2402_;
}
else
{
lean_inc(v_a_2401_);
lean_dec(v___x_2400_);
v___x_2403_ = lean_box(0);
v_isShared_2404_ = v_isSharedCheck_2408_;
goto v_resetjp_2402_;
}
v_resetjp_2402_:
{
lean_object* v___x_2406_; 
if (v_isShared_2404_ == 0)
{
v___x_2406_ = v___x_2403_;
goto v_reusejp_2405_;
}
else
{
lean_object* v_reuseFailAlloc_2407_; 
v_reuseFailAlloc_2407_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2407_, 0, v_a_2401_);
v___x_2406_ = v_reuseFailAlloc_2407_;
goto v_reusejp_2405_;
}
v_reusejp_2405_:
{
return v___x_2406_;
}
}
}
else
{
lean_object* v_a_2409_; lean_object* v_fst_2410_; lean_object* v_snd_2411_; lean_object* v___x_2412_; 
v_a_2409_ = lean_ctor_get(v___x_2400_, 0);
lean_inc(v_a_2409_);
lean_dec_ref_known(v___x_2400_, 1);
v_fst_2410_ = lean_ctor_get(v_a_2409_, 0);
lean_inc_n(v_fst_2410_, 2);
v_snd_2411_ = lean_ctor_get(v_a_2409_, 1);
lean_inc(v_snd_2411_);
lean_dec(v_a_2409_);
v___x_2412_ = lp_TensorEngine_PrimCheck_vector(v_fst_2410_, v_snd_2411_);
if (lean_obj_tag(v___x_2412_) == 0)
{
lean_object* v_a_2413_; lean_object* v___x_2415_; uint8_t v_isShared_2416_; uint8_t v_isSharedCheck_2420_; 
lean_dec(v_fst_2410_);
lean_dec(v_fst_2398_);
v_a_2413_ = lean_ctor_get(v___x_2412_, 0);
v_isSharedCheck_2420_ = !lean_is_exclusive(v___x_2412_);
if (v_isSharedCheck_2420_ == 0)
{
v___x_2415_ = v___x_2412_;
v_isShared_2416_ = v_isSharedCheck_2420_;
goto v_resetjp_2414_;
}
else
{
lean_inc(v_a_2413_);
lean_dec(v___x_2412_);
v___x_2415_ = lean_box(0);
v_isShared_2416_ = v_isSharedCheck_2420_;
goto v_resetjp_2414_;
}
v_resetjp_2414_:
{
lean_object* v___x_2418_; 
if (v_isShared_2416_ == 0)
{
v___x_2418_ = v___x_2415_;
goto v_reusejp_2417_;
}
else
{
lean_object* v_reuseFailAlloc_2419_; 
v_reuseFailAlloc_2419_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2419_, 0, v_a_2413_);
v___x_2418_ = v_reuseFailAlloc_2419_;
goto v_reusejp_2417_;
}
v_reusejp_2417_:
{
return v___x_2418_;
}
}
}
else
{
lean_object* v_a_2421_; lean_object* v_fst_2422_; lean_object* v_snd_2423_; lean_object* v___x_2424_; lean_object* v___x_2425_; lean_object* v___x_2426_; 
v_a_2421_ = lean_ctor_get(v___x_2412_, 0);
lean_inc(v_a_2421_);
lean_dec_ref_known(v___x_2412_, 1);
v_fst_2422_ = lean_ctor_get(v_a_2421_, 0);
lean_inc(v_fst_2422_);
v_snd_2423_ = lean_ctor_get(v_a_2421_, 1);
lean_inc(v_snd_2423_);
lean_dec(v_a_2421_);
v___x_2424_ = l_List_finRange(v_fst_2410_);
v___x_2425_ = lean_box(0);
v___x_2426_ = lp_TensorEngine_List_mapM_loop___at___00run_spec__20(v_fst_2422_, v_fst_2398_, v___x_2424_, v___x_2425_, v_snd_2423_);
lean_dec(v_fst_2398_);
return v___x_2426_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_2427_, lean_object* v_a_2428_){
_start:
{
lean_object* v_res_2429_; 
v_res_2429_ = lp_TensorEngine_run(v_x_2427_, v_a_2428_);
lean_dec_ref(v_x_2427_);
return v_res_2429_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0(lean_object* v_K_2430_, lean_object* v_n_2431_, lean_object* v_dy_2432_, lean_object* v_x_2433_, lean_object* v_j_2434_){
_start:
{
double v___x_2435_; 
v___x_2435_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___redArg(v_K_2430_, v_dy_2432_, v_x_2433_, v_j_2434_);
return v___x_2435_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0___boxed(lean_object* v_K_2436_, lean_object* v_n_2437_, lean_object* v_dy_2438_, lean_object* v_x_2439_, lean_object* v_j_2440_){
_start:
{
double v_res_2441_; lean_object* v_r_2442_; 
v_res_2441_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___at___00run_spec__0(v_K_2436_, v_n_2437_, v_dy_2438_, v_x_2439_, v_j_2440_);
lean_dec(v_n_2437_);
v_r_2442_ = lean_box_float(v_res_2441_);
return v_r_2442_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1(lean_object* v_K_2443_, lean_object* v_n_2444_, lean_object* v_dy_2445_, lean_object* v_j_2446_){
_start:
{
double v___x_2447_; 
v___x_2447_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___redArg(v_K_2443_, v_dy_2445_, v_j_2446_);
return v___x_2447_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1___boxed(lean_object* v_K_2448_, lean_object* v_n_2449_, lean_object* v_dy_2450_, lean_object* v_j_2451_){
_start:
{
double v_res_2452_; lean_object* v_r_2453_; 
v_res_2452_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___at___00run_spec__1(v_K_2448_, v_n_2449_, v_dy_2450_, v_j_2451_);
lean_dec(v_n_2449_);
v_r_2453_ = lean_box_float(v_res_2452_);
return v_r_2453_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2(lean_object* v_n_2454_, lean_object* v_K_2455_, lean_object* v_dy_2456_, lean_object* v_j_2457_){
_start:
{
double v___x_2458_; 
v___x_2458_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___redArg(v_K_2455_, v_dy_2456_, v_j_2457_);
return v___x_2458_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2___boxed(lean_object* v_n_2459_, lean_object* v_K_2460_, lean_object* v_dy_2461_, lean_object* v_j_2462_){
_start:
{
double v_res_2463_; lean_object* v_r_2464_; 
v_res_2463_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___at___00run_spec__2(v_n_2459_, v_K_2460_, v_dy_2461_, v_j_2462_);
lean_dec(v_n_2459_);
v_r_2464_ = lean_box_float(v_res_2463_);
return v_r_2464_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3(lean_object* v_range_2465_, lean_object* v_b_2466_, lean_object* v_i_2467_, lean_object* v_hs_2468_, lean_object* v_hl_2469_, lean_object* v___y_2470_){
_start:
{
lean_object* v___x_2471_; 
v___x_2471_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___redArg(v_range_2465_, v_b_2466_, v_i_2467_, v___y_2470_);
return v___x_2471_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3___boxed(lean_object* v_range_2472_, lean_object* v_b_2473_, lean_object* v_i_2474_, lean_object* v_hs_2475_, lean_object* v_hl_2476_, lean_object* v___y_2477_){
_start:
{
lean_object* v_res_2478_; 
v_res_2478_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00run_spec__3(v_range_2472_, v_b_2473_, v_i_2474_, v_hs_2475_, v_hl_2476_, v___y_2477_);
lean_dec_ref(v_range_2472_);
return v_res_2478_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9(lean_object* v_n_2479_, double v_factor_2480_, lean_object* v_step_2481_, lean_object* v_x_2482_, lean_object* v_branch_2483_, lean_object* v_i_2484_){
_start:
{
double v___x_2485_; 
v___x_2485_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___redArg(v_factor_2480_, v_step_2481_, v_x_2482_, v_branch_2483_, v_i_2484_);
return v___x_2485_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9___boxed(lean_object* v_n_2486_, lean_object* v_factor_2487_, lean_object* v_step_2488_, lean_object* v_x_2489_, lean_object* v_branch_2490_, lean_object* v_i_2491_){
_start:
{
double v_factor_boxed_2492_; double v_res_2493_; lean_object* v_r_2494_; 
v_factor_boxed_2492_ = lean_unbox_float(v_factor_2487_);
lean_dec_ref(v_factor_2487_);
v_res_2493_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___at___00TensorEngine_Ops_normResidualVjpX___at___00run_spec__8_spec__9(v_n_2486_, v_factor_boxed_2492_, v_step_2488_, v_x_2489_, v_branch_2490_, v_i_2491_);
lean_dec(v_n_2486_);
v_r_2494_ = lean_box_float(v_res_2493_);
return v_r_2494_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_2497_; lean_object* v___x_2498_; 
v___x_2497_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_2498_ = lp_TensorEngine_PrimCheck_mainWith(v___x_2497_);
return v___x_2498_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_2499_){
_start:
{
lean_object* v_res_2500_; 
v_res_2500_ = _lean_main();
return v_res_2500_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_NormResidual(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Gelu(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Elementwise(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_NormResidual(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Gelu(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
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
  res = initialize_TensorEngine_PrimCheck_Elementwise(1 /* builtin */);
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
