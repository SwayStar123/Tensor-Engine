// Lean compiler output
// Module: PrimCheck
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_float_decLe(double, double);
double lean_float_sub(double, double);
double exp(double);
double lean_float_div(double, double);
lean_object* lean_nat_mul(lean_object*, lean_object*);
double lean_float_negate(double);
lean_object* lean_nat_add(lean_object*, lean_object*);
double pow(double, double);
double cos(double);
double sin(double);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
double sqrt(double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_values(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1(double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0(double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0(double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg(lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__5(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__6(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__7(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "linearT"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "rmsnorm"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
static const lean_string_object lp_TensorEngine_run___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_run___closed__4 = (const lean_object*)&lp_TensorEngine_run___closed__4_value;
static const lean_string_object lp_TensorEngine_run___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_run___closed__5 = (const lean_object*)&lp_TensorEngine_run___closed__5_value;
static const lean_string_object lp_TensorEngine_run___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "rope"};
static const lean_object* lp_TensorEngine_run___closed__6 = (const lean_object*)&lp_TensorEngine_run___closed__6_value;
static const lean_string_object lp_TensorEngine_run___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__7 = (const lean_object*)&lp_TensorEngine_run___closed__7_value;
static const lean_string_object lp_TensorEngine_run___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__8 = (const lean_object*)&lp_TensorEngine_run___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17(lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1(double v_base_1_, lean_object* v_h_2_, lean_object* v_i_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; double v___x_6_; double v___x_7_; lean_object* v___x_8_; double v___x_9_; double v___x_10_; double v___x_11_; 
v___x_4_ = lean_unsigned_to_nat(2u);
v___x_5_ = lean_nat_mul(v___x_4_, v_i_3_);
v___x_6_ = lean_float_of_nat(v___x_5_);
v___x_7_ = lean_float_negate(v___x_6_);
v___x_8_ = lean_nat_add(v_h_2_, v_h_2_);
v___x_9_ = lean_float_of_nat(v___x_8_);
v___x_10_ = lean_float_div(v___x_7_, v___x_9_);
v___x_11_ = pow(v_base_1_, v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1___boxed(lean_object* v_base_12_, lean_object* v_h_13_, lean_object* v_i_14_){
_start:
{
double v_base_boxed_15_; double v_res_16_; lean_object* v_r_17_; 
v_base_boxed_15_ = lean_unbox_float(v_base_12_);
lean_dec_ref(v_base_12_);
v_res_16_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1(v_base_boxed_15_, v_h_13_, v_i_14_);
lean_dec(v_i_14_);
lean_dec(v_h_13_);
v_r_17_ = lean_box_float(v_res_16_);
return v_r_17_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0(double v_base_18_, lean_object* v_t_19_, lean_object* v_h_20_, lean_object* v_i_21_){
_start:
{
double v___x_22_; double v___x_23_; double v___x_24_; 
v___x_22_ = lean_float_of_nat(v_t_19_);
v___x_23_ = lp_TensorEngine_TensorEngine_Ops_ropeInvFreq___at___00TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0_spec__1(v_base_18_, v_h_20_, v_i_21_);
v___x_24_ = lean_float_mul(v___x_22_, v___x_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0___boxed(lean_object* v_base_25_, lean_object* v_t_26_, lean_object* v_h_27_, lean_object* v_i_28_){
_start:
{
double v_base_boxed_29_; double v_res_30_; lean_object* v_r_31_; 
v_base_boxed_29_ = lean_unbox_float(v_base_25_);
lean_dec_ref(v_base_25_);
v_res_30_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0(v_base_boxed_29_, v_t_26_, v_h_27_, v_i_28_);
lean_dec(v_i_28_);
lean_dec(v_h_27_);
v_r_31_ = lean_box_float(v_res_30_);
return v_r_31_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1(lean_object* v_x_32_, double v_base_33_, lean_object* v_t_34_, lean_object* v_h_35_, lean_object* v_i_36_){
_start:
{
lean_object* v___x_37_; double v___x_38_; double v___x_39_; double v___x_40_; double v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; double v___x_44_; double v___x_45_; double v___x_46_; double v___x_47_; 
lean_inc_ref(v_x_32_);
lean_inc(v_i_36_);
v___x_37_ = lean_apply_1(v_x_32_, v_i_36_);
v___x_38_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0(v_base_33_, v_t_34_, v_h_35_, v_i_36_);
v___x_39_ = sin(v___x_38_);
v___x_40_ = lean_unbox_float(v___x_37_);
lean_dec_ref(v___x_37_);
v___x_41_ = lean_float_mul(v___x_40_, v___x_39_);
v___x_42_ = lean_nat_add(v_h_35_, v_i_36_);
lean_dec(v_i_36_);
v___x_43_ = lean_apply_1(v_x_32_, v___x_42_);
v___x_44_ = cos(v___x_38_);
v___x_45_ = lean_unbox_float(v___x_43_);
lean_dec_ref(v___x_43_);
v___x_46_ = lean_float_mul(v___x_45_, v___x_44_);
v___x_47_ = lean_float_add(v___x_41_, v___x_46_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1___boxed(lean_object* v_x_48_, lean_object* v_base_49_, lean_object* v_t_50_, lean_object* v_h_51_, lean_object* v_i_52_){
_start:
{
double v_base_boxed_53_; double v_res_54_; lean_object* v_r_55_; 
v_base_boxed_53_ = lean_unbox_float(v_base_49_);
lean_dec_ref(v_base_49_);
v_res_54_ = lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1(v_x_48_, v_base_boxed_53_, v_t_50_, v_h_51_, v_i_52_);
lean_dec(v_h_51_);
v_r_55_ = lean_box_float(v_res_54_);
return v_r_55_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0(lean_object* v_x_56_, double v_base_57_, lean_object* v_t_58_, lean_object* v_h_59_, lean_object* v_i_60_){
_start:
{
lean_object* v___x_61_; double v___x_62_; double v___x_63_; double v___x_64_; double v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; double v___x_68_; double v___x_69_; double v___x_70_; double v___x_71_; 
lean_inc_ref(v_x_56_);
lean_inc(v_i_60_);
v___x_61_ = lean_apply_1(v_x_56_, v_i_60_);
v___x_62_ = lp_TensorEngine_TensorEngine_Ops_ropeAngle___at___00TensorEngine_Ops_rope___at___00run_spec__0_spec__0(v_base_57_, v_t_58_, v_h_59_, v_i_60_);
v___x_63_ = cos(v___x_62_);
v___x_64_ = lean_unbox_float(v___x_61_);
lean_dec_ref(v___x_61_);
v___x_65_ = lean_float_mul(v___x_64_, v___x_63_);
v___x_66_ = lean_nat_add(v_h_59_, v_i_60_);
lean_dec(v_i_60_);
v___x_67_ = lean_apply_1(v_x_56_, v___x_66_);
v___x_68_ = sin(v___x_62_);
v___x_69_ = lean_unbox_float(v___x_67_);
lean_dec_ref(v___x_67_);
v___x_70_ = lean_float_mul(v___x_69_, v___x_68_);
v___x_71_ = lean_float_sub(v___x_65_, v___x_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0___boxed(lean_object* v_x_72_, lean_object* v_base_73_, lean_object* v_t_74_, lean_object* v_h_75_, lean_object* v_i_76_){
_start:
{
double v_base_boxed_77_; double v_res_78_; lean_object* v_r_79_; 
v_base_boxed_77_ = lean_unbox_float(v_base_73_);
lean_dec_ref(v_base_73_);
v_res_78_ = lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0(v_x_72_, v_base_boxed_77_, v_t_74_, v_h_75_, v_i_76_);
lean_dec(v_h_75_);
v_r_79_ = lean_box_float(v_res_78_);
return v_r_79_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0(double v_base_80_, lean_object* v_t_81_, lean_object* v_h_82_, lean_object* v_x_83_, lean_object* v_i_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___f_86_; lean_object* v___x_87_; lean_object* v___f_88_; lean_object* v___x_89_; double v___x_90_; 
v___x_85_ = lean_box_float(v_base_80_);
lean_inc_n(v_h_82_, 2);
lean_inc(v_t_81_);
lean_inc_ref(v_x_83_);
v___f_86_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__0___boxed), 5, 4);
lean_closure_set(v___f_86_, 0, v_x_83_);
lean_closure_set(v___f_86_, 1, v___x_85_);
lean_closure_set(v___f_86_, 2, v_t_81_);
lean_closure_set(v___f_86_, 3, v_h_82_);
v___x_87_ = lean_box_float(v_base_80_);
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___lam__1___boxed), 5, 4);
lean_closure_set(v___f_88_, 0, v_x_83_);
lean_closure_set(v___f_88_, 1, v___x_87_);
lean_closure_set(v___f_88_, 2, v_t_81_);
lean_closure_set(v___f_88_, 3, v_h_82_);
v___x_89_ = l_Fin_addCases___redArg(v_h_82_, v___f_86_, v___f_88_, v_i_84_);
lean_dec(v_h_82_);
v___x_90_ = lean_unbox_float(v___x_89_);
lean_dec(v___x_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0___boxed(lean_object* v_base_91_, lean_object* v_t_92_, lean_object* v_h_93_, lean_object* v_x_94_, lean_object* v_i_95_){
_start:
{
double v_base_boxed_96_; double v_res_97_; lean_object* v_r_98_; 
v_base_boxed_96_ = lean_unbox_float(v_base_91_);
lean_dec_ref(v_base_91_);
v_res_97_ = lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0(v_base_boxed_96_, v_t_92_, v_h_93_, v_x_94_, v_i_95_);
v_r_98_ = lean_box_float(v_res_97_);
return v_r_98_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_99_, double v_fst_100_, lean_object* v_fst_101_, lean_object* v_pos_102_, lean_object* v___y_103_){
_start:
{
lean_object* v___x_104_; double v___x_105_; 
lean_inc(v_pos_102_);
v___x_104_ = lean_apply_1(v_fst_99_, v_pos_102_);
v___x_105_ = lp_TensorEngine_TensorEngine_Ops_rope___at___00run_spec__0(v_fst_100_, v_pos_102_, v_fst_101_, v___x_104_, v___y_103_);
return v___x_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_106_, lean_object* v_fst_107_, lean_object* v_fst_108_, lean_object* v_pos_109_, lean_object* v___y_110_){
_start:
{
double v_fst_7476__boxed_111_; double v_res_112_; lean_object* v_r_113_; 
v_fst_7476__boxed_111_ = lean_unbox_float(v_fst_107_);
lean_dec_ref(v_fst_107_);
v_res_112_ = lp_TensorEngine_run___lam__0(v_fst_106_, v_fst_7476__boxed_111_, v_fst_108_, v_pos_109_, v___y_110_);
v_r_113_ = lean_box_float(v_res_112_);
return v_r_113_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0(lean_object* v_v_114_, lean_object* v_c_115_, lean_object* v_k_116_){
_start:
{
lean_object* v___x_117_; double v___x_118_; 
v___x_117_ = lean_apply_2(v_v_114_, v_k_116_, v_c_115_);
v___x_118_ = lean_unbox_float(v___x_117_);
lean_dec_ref(v___x_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0___boxed(lean_object* v_v_119_, lean_object* v_c_120_, lean_object* v_k_121_){
_start:
{
double v_res_122_; lean_object* v_r_123_; 
v_res_122_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0(v_v_119_, v_c_120_, v_k_121_);
v_r_123_ = lean_box_float(v_res_122_);
return v_r_123_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0(lean_object* v_p_124_, lean_object* v_v_125_, lean_object* v_k_126_){
_start:
{
lean_object* v___x_127_; lean_object* v___x_128_; double v___x_129_; double v___x_130_; double v___x_131_; 
lean_inc(v_k_126_);
v___x_127_ = lean_apply_1(v_p_124_, v_k_126_);
v___x_128_ = lean_apply_1(v_v_125_, v_k_126_);
v___x_129_ = lean_unbox_float(v___x_127_);
lean_dec_ref(v___x_127_);
v___x_130_ = lean_unbox_float(v___x_128_);
lean_dec_ref(v___x_128_);
v___x_131_ = lean_float_mul(v___x_129_, v___x_130_);
return v___x_131_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0___boxed(lean_object* v_p_132_, lean_object* v_v_133_, lean_object* v_k_134_){
_start:
{
double v_res_135_; lean_object* v_r_136_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0(v_p_132_, v_v_133_, v_k_134_);
v_r_136_ = lean_box_float(v_res_135_);
return v_r_136_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11(lean_object* v_f_137_, double v_x_138_, lean_object* v_x_139_){
_start:
{
if (lean_obj_tag(v_x_139_) == 0)
{
lean_dec_ref(v_f_137_);
return v_x_138_;
}
else
{
lean_object* v_head_140_; lean_object* v_tail_141_; lean_object* v___x_142_; double v___x_143_; double v___x_144_; 
v_head_140_ = lean_ctor_get(v_x_139_, 0);
lean_inc(v_head_140_);
v_tail_141_ = lean_ctor_get(v_x_139_, 1);
lean_inc(v_tail_141_);
lean_dec_ref_known(v_x_139_, 2);
lean_inc_ref(v_f_137_);
v___x_142_ = lean_apply_1(v_f_137_, v_head_140_);
v___x_143_ = lean_unbox_float(v___x_142_);
lean_dec_ref(v___x_142_);
v___x_144_ = lean_float_add(v_x_138_, v___x_143_);
v_x_138_ = v___x_144_;
v_x_139_ = v_tail_141_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11___boxed(lean_object* v_f_146_, lean_object* v_x_147_, lean_object* v_x_148_){
_start:
{
double v_x_7505__boxed_149_; double v_res_150_; lean_object* v_r_151_; 
v_x_7505__boxed_149_ = lean_unbox_float(v_x_147_);
lean_dec_ref(v_x_147_);
v_res_150_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11(v_f_146_, v_x_7505__boxed_149_, v_x_148_);
v_r_151_ = lean_box_float(v_res_150_);
return v_r_151_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0(void){
_start:
{
lean_object* v___x_152_; double v___x_153_; 
v___x_152_ = lean_unsigned_to_nat(0u);
v___x_153_ = lean_float_of_nat(v___x_152_);
return v___x_153_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(lean_object* v_n_154_, lean_object* v_f_155_){
_start:
{
double v___x_156_; lean_object* v___x_157_; double v___x_158_; 
v___x_156_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0);
v___x_157_ = l_List_finRange(v_n_154_);
v___x_158_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4_spec__11(v_f_155_, v___x_156_, v___x_157_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___boxed(lean_object* v_n_159_, lean_object* v_f_160_){
_start:
{
double v_res_161_; lean_object* v_r_162_; 
v_res_161_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(v_n_159_, v_f_160_);
v_r_162_ = lean_box_float(v_res_161_);
return v_r_162_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2(lean_object* v_T_163_, lean_object* v_p_164_, lean_object* v_v_165_){
_start:
{
lean_object* v___f_166_; double v___x_167_; 
v___f_166_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___lam__0___boxed), 3, 2);
lean_closure_set(v___f_166_, 0, v_p_164_);
lean_closure_set(v___f_166_, 1, v_v_165_);
v___x_167_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(v_T_163_, v___f_166_);
return v___x_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2___boxed(lean_object* v_T_168_, lean_object* v_p_169_, lean_object* v_v_170_){
_start:
{
double v_res_171_; lean_object* v_r_172_; 
v_res_171_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2(v_T_168_, v_p_169_, v_v_170_);
v_r_172_ = lean_box_float(v_res_171_);
return v_r_172_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg(lean_object* v_Tk_173_, lean_object* v_p_174_, lean_object* v_v_175_, lean_object* v_q_176_, lean_object* v_c_177_){
_start:
{
lean_object* v___f_178_; lean_object* v___x_179_; double v___x_180_; 
v___f_178_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_178_, 0, v_v_175_);
lean_closure_set(v___f_178_, 1, v_c_177_);
v___x_179_ = lean_apply_1(v_p_174_, v_q_176_);
v___x_180_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2(v_Tk_173_, v___x_179_, v___f_178_);
return v___x_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg___boxed(lean_object* v_Tk_181_, lean_object* v_p_182_, lean_object* v_v_183_, lean_object* v_q_184_, lean_object* v_c_185_){
_start:
{
double v_res_186_; lean_object* v_r_187_; 
v_res_186_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg(v_Tk_181_, v_p_182_, v_v_183_, v_q_184_, v_c_185_);
v_r_187_ = lean_box_float(v_res_186_);
return v_r_187_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v_fst_188_, lean_object* v_fst_189_, lean_object* v_fst_190_, lean_object* v___y_191_, lean_object* v___y_192_){
_start:
{
double v___x_193_; 
v___x_193_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg(v_fst_188_, v_fst_189_, v_fst_190_, v___y_191_, v___y_192_);
return v___x_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v_fst_194_, lean_object* v_fst_195_, lean_object* v_fst_196_, lean_object* v___y_197_, lean_object* v___y_198_){
_start:
{
double v_res_199_; lean_object* v_r_200_; 
v_res_199_ = lp_TensorEngine_run___lam__1(v_fst_194_, v_fst_195_, v_fst_196_, v___y_197_, v___y_198_);
v_r_200_ = lean_box_float(v_res_199_);
return v_r_200_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg(lean_object* v_q_201_, lean_object* v_s_202_, double v_x_203_, lean_object* v_x_204_){
_start:
{
if (lean_obj_tag(v_x_204_) == 0)
{
lean_dec_ref(v_s_202_);
return v_x_203_;
}
else
{
lean_object* v_head_205_; lean_object* v_tail_206_; uint8_t v___x_207_; 
v_head_205_ = lean_ctor_get(v_x_204_, 0);
lean_inc(v_head_205_);
v_tail_206_ = lean_ctor_get(v_x_204_, 1);
lean_inc(v_tail_206_);
lean_dec_ref_known(v_x_204_, 2);
v___x_207_ = lean_nat_dec_le(v_head_205_, v_q_201_);
if (v___x_207_ == 0)
{
lean_dec(v_head_205_);
v_x_204_ = v_tail_206_;
goto _start;
}
else
{
lean_object* v___x_209_; double v___x_210_; uint8_t v___x_211_; 
lean_inc_ref(v_s_202_);
v___x_209_ = lean_apply_1(v_s_202_, v_head_205_);
v___x_210_ = lean_unbox_float(v___x_209_);
v___x_211_ = lean_float_decLe(v_x_203_, v___x_210_);
if (v___x_211_ == 0)
{
lean_dec_ref(v___x_209_);
v_x_204_ = v_tail_206_;
goto _start;
}
else
{
double v___x_213_; 
v___x_213_ = lean_unbox_float(v___x_209_);
lean_dec_ref(v___x_209_);
v_x_203_ = v___x_213_;
v_x_204_ = v_tail_206_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg___boxed(lean_object* v_q_215_, lean_object* v_s_216_, lean_object* v_x_217_, lean_object* v_x_218_){
_start:
{
double v_x_7562__boxed_219_; double v_res_220_; lean_object* v_r_221_; 
v_x_7562__boxed_219_ = lean_unbox_float(v_x_217_);
lean_dec_ref(v_x_217_);
v_res_220_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg(v_q_215_, v_s_216_, v_x_7562__boxed_219_, v_x_218_);
lean_dec(v_q_215_);
v_r_221_ = lean_box_float(v_res_220_);
return v_r_221_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14(lean_object* v_T_222_, lean_object* v_q_223_, lean_object* v_s_224_){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; double v___x_227_; double v___x_228_; 
lean_inc_ref(v_s_224_);
lean_inc(v_q_223_);
v___x_225_ = lean_apply_1(v_s_224_, v_q_223_);
v___x_226_ = l_List_finRange(v_T_222_);
v___x_227_ = lean_unbox_float(v___x_225_);
lean_dec_ref(v___x_225_);
v___x_228_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg(v_q_223_, v_s_224_, v___x_227_, v___x_226_);
lean_dec(v_q_223_);
return v___x_228_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14___boxed(lean_object* v_T_229_, lean_object* v_q_230_, lean_object* v_s_231_){
_start:
{
double v_res_232_; lean_object* v_r_233_; 
v_res_232_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14(v_T_229_, v_q_230_, v_s_231_);
v_r_233_ = lean_box_float(v_res_232_);
return v_r_233_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7(lean_object* v_T_234_, lean_object* v_q_235_, lean_object* v_s_236_, lean_object* v_k_237_){
_start:
{
uint8_t v___x_238_; 
v___x_238_ = lean_nat_dec_le(v_k_237_, v_q_235_);
if (v___x_238_ == 0)
{
double v___x_239_; 
lean_dec(v_k_237_);
lean_dec_ref(v_s_236_);
lean_dec(v_q_235_);
lean_dec(v_T_234_);
v___x_239_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4___closed__0);
return v___x_239_;
}
else
{
lean_object* v___x_240_; double v___x_241_; double v___x_242_; double v___x_243_; double v___x_244_; 
lean_inc_ref(v_s_236_);
v___x_240_ = lean_apply_1(v_s_236_, v_k_237_);
v___x_241_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14(v_T_234_, v_q_235_, v_s_236_);
v___x_242_ = lean_unbox_float(v___x_240_);
lean_dec_ref(v___x_240_);
v___x_243_ = lean_float_sub(v___x_242_, v___x_241_);
v___x_244_ = exp(v___x_243_);
return v___x_244_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7___boxed(lean_object* v_T_245_, lean_object* v_q_246_, lean_object* v_s_247_, lean_object* v_k_248_){
_start:
{
double v_res_249_; lean_object* v_r_250_; 
v_res_249_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7(v_T_245_, v_q_246_, v_s_247_, v_k_248_);
v_r_250_ = lean_box_float(v_res_249_);
return v_r_250_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0(lean_object* v_T_251_, lean_object* v_q_252_, lean_object* v_s_253_, lean_object* v___y_254_){
_start:
{
double v___x_255_; 
v___x_255_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7(v_T_251_, v_q_252_, v_s_253_, v___y_254_);
return v___x_255_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0___boxed(lean_object* v_T_256_, lean_object* v_q_257_, lean_object* v_s_258_, lean_object* v___y_259_){
_start:
{
double v_res_260_; lean_object* v_r_261_; 
v_res_260_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0(v_T_256_, v_q_257_, v_s_258_, v___y_259_);
v_r_261_ = lean_box_float(v_res_260_);
return v_r_261_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4(lean_object* v_T_262_, lean_object* v_q_263_, lean_object* v_s_264_, lean_object* v_k_265_){
_start:
{
lean_object* v___f_266_; double v___x_267_; double v___x_268_; double v___x_269_; 
lean_inc_ref(v_s_264_);
lean_inc(v_q_263_);
lean_inc_n(v_T_262_, 2);
v___f_266_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___lam__0___boxed), 4, 3);
lean_closure_set(v___f_266_, 0, v_T_262_);
lean_closure_set(v___f_266_, 1, v_q_263_);
lean_closure_set(v___f_266_, 2, v_s_264_);
v___x_267_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7(v_T_262_, v_q_263_, v_s_264_, v_k_265_);
v___x_268_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(v_T_262_, v___f_266_);
v___x_269_ = lean_float_div(v___x_267_, v___x_268_);
return v___x_269_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4___boxed(lean_object* v_T_270_, lean_object* v_q_271_, lean_object* v_s_272_, lean_object* v_k_273_){
_start:
{
double v_res_274_; lean_object* v_r_275_; 
v_res_274_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4(v_T_270_, v_q_271_, v_s_272_, v_k_273_);
v_r_275_ = lean_box_float(v_res_274_);
return v_r_275_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2(lean_object* v_T_276_, lean_object* v_s_277_, lean_object* v_q_278_, lean_object* v_a_279_){
_start:
{
lean_object* v___x_280_; double v___x_281_; 
lean_inc(v_q_278_);
v___x_280_ = lean_apply_1(v_s_277_, v_q_278_);
v___x_281_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4(v_T_276_, v_q_278_, v___x_280_, v_a_279_);
return v___x_281_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2___boxed(lean_object* v_T_282_, lean_object* v_s_283_, lean_object* v_q_284_, lean_object* v_a_285_){
_start:
{
double v_res_286_; lean_object* v_r_287_; 
v_res_286_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2(v_T_282_, v_s_283_, v_q_284_, v_a_285_);
v_r_287_ = lean_box_float(v_res_286_);
return v_r_287_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__2(lean_object* v_fst_288_, lean_object* v_fst_289_, lean_object* v___y_290_, lean_object* v___y_291_){
_start:
{
double v___x_292_; 
v___x_292_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00run_spec__2(v_fst_288_, v_fst_289_, v___y_290_, v___y_291_);
return v___x_292_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__2___boxed(lean_object* v_fst_293_, lean_object* v_fst_294_, lean_object* v___y_295_, lean_object* v___y_296_){
_start:
{
double v_res_297_; lean_object* v_r_298_; 
v_res_297_ = lp_TensorEngine_run___lam__2(v_fst_293_, v_fst_294_, v___y_295_, v___y_296_);
v_r_298_ = lean_box_float(v_res_297_);
return v_r_298_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0(lean_object* v_w_299_, lean_object* v_x_300_, lean_object* v_j_301_){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; double v___x_304_; double v___x_305_; double v___x_306_; 
lean_inc(v_j_301_);
v___x_302_ = lean_apply_1(v_w_299_, v_j_301_);
v___x_303_ = lean_apply_1(v_x_300_, v_j_301_);
v___x_304_ = lean_unbox_float(v___x_302_);
lean_dec_ref(v___x_302_);
v___x_305_ = lean_unbox_float(v___x_303_);
lean_dec_ref(v___x_303_);
v___x_306_ = lean_float_mul(v___x_304_, v___x_305_);
return v___x_306_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0___boxed(lean_object* v_w_307_, lean_object* v_x_308_, lean_object* v_j_309_){
_start:
{
double v_res_310_; lean_object* v_r_311_; 
v_res_310_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0(v_w_307_, v_x_308_, v_j_309_);
v_r_311_ = lean_box_float(v_res_310_);
return v_r_311_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(lean_object* v_n_312_, lean_object* v_w_313_, lean_object* v_x_314_){
_start:
{
lean_object* v___f_315_; double v___x_316_; 
v___f_315_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___lam__0___boxed), 3, 2);
lean_closure_set(v___f_315_, 0, v_w_313_);
lean_closure_set(v___f_315_, 1, v_x_314_);
v___x_316_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(v_n_312_, v___f_315_);
return v___x_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6___boxed(lean_object* v_n_317_, lean_object* v_w_318_, lean_object* v_x_319_){
_start:
{
double v_res_320_; lean_object* v_r_321_; 
v_res_320_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(v_n_317_, v_w_318_, v_x_319_);
v_r_321_ = lean_box_float(v_res_320_);
return v_r_321_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg(lean_object* v_d_322_, double v_factor_323_, lean_object* v_a_324_, lean_object* v_b_325_, lean_object* v_q_326_, lean_object* v_k_327_){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; double v___x_330_; double v___x_331_; 
v___x_328_ = lean_apply_1(v_a_324_, v_q_326_);
v___x_329_ = lean_apply_1(v_b_325_, v_k_327_);
v___x_330_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(v_d_322_, v___x_328_, v___x_329_);
v___x_331_ = lean_float_mul(v___x_330_, v_factor_323_);
return v___x_331_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg___boxed(lean_object* v_d_332_, lean_object* v_factor_333_, lean_object* v_a_334_, lean_object* v_b_335_, lean_object* v_q_336_, lean_object* v_k_337_){
_start:
{
double v_factor_boxed_338_; double v_res_339_; lean_object* v_r_340_; 
v_factor_boxed_338_ = lean_unbox_float(v_factor_333_);
lean_dec_ref(v_factor_333_);
v_res_339_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg(v_d_332_, v_factor_boxed_338_, v_a_334_, v_b_335_, v_q_336_, v_k_337_);
v_r_340_ = lean_box_float(v_res_339_);
return v_r_340_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__3(lean_object* v_fst_341_, double v_fst_342_, lean_object* v_fst_343_, lean_object* v_fst_344_, lean_object* v___y_345_, lean_object* v___y_346_){
_start:
{
double v___x_347_; 
v___x_347_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg(v_fst_341_, v_fst_342_, v_fst_343_, v_fst_344_, v___y_345_, v___y_346_);
return v___x_347_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__3___boxed(lean_object* v_fst_348_, lean_object* v_fst_349_, lean_object* v_fst_350_, lean_object* v_fst_351_, lean_object* v___y_352_, lean_object* v___y_353_){
_start:
{
double v_fst_7670__boxed_354_; double v_res_355_; lean_object* v_r_356_; 
v_fst_7670__boxed_354_ = lean_unbox_float(v_fst_349_);
lean_dec_ref(v_fst_349_);
v_res_355_ = lp_TensorEngine_run___lam__3(v_fst_348_, v_fst_7670__boxed_354_, v_fst_350_, v_fst_351_, v___y_352_, v___y_353_);
v_r_356_ = lean_box_float(v_res_355_);
return v_r_356_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0(lean_object* v_x_357_, lean_object* v_j_358_){
_start:
{
lean_object* v___x_359_; double v___x_360_; double v___x_361_; double v___x_362_; 
v___x_359_ = lean_apply_1(v_x_357_, v_j_358_);
v___x_360_ = lean_unbox_float(v___x_359_);
v___x_361_ = lean_unbox_float(v___x_359_);
lean_dec_ref(v___x_359_);
v___x_362_ = lean_float_mul(v___x_360_, v___x_361_);
return v___x_362_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0___boxed(lean_object* v_x_363_, lean_object* v_j_364_){
_start:
{
double v_res_365_; lean_object* v_r_366_; 
v_res_365_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0(v_x_363_, v_j_364_);
v_r_366_ = lean_box_float(v_res_365_);
return v_r_366_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8(lean_object* v_n_367_, lean_object* v_x_368_){
_start:
{
lean_object* v___f_369_; double v___x_370_; double v___x_371_; double v___x_372_; 
v___f_369_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___lam__0___boxed), 2, 1);
lean_closure_set(v___f_369_, 0, v_x_368_);
lean_inc(v_n_367_);
v___x_370_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00run_spec__1_spec__2_spec__4(v_n_367_, v___f_369_);
v___x_371_ = lean_float_of_nat(v_n_367_);
v___x_372_ = lean_float_div(v___x_370_, v___x_371_);
return v___x_372_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8___boxed(lean_object* v_n_373_, lean_object* v_x_374_){
_start:
{
double v_res_375_; lean_object* v_r_376_; 
v_res_375_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8(v_n_373_, v_x_374_);
v_r_376_ = lean_box_float(v_res_375_);
return v_r_376_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0(void){
_start:
{
lean_object* v___x_377_; double v___x_378_; 
v___x_377_ = lean_unsigned_to_nat(1u);
v___x_378_ = lean_float_of_nat(v___x_377_);
return v___x_378_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4(lean_object* v_n_379_, double v_eps_380_, lean_object* v_x_381_, lean_object* v_i_382_){
_start:
{
lean_object* v___x_383_; double v___x_384_; double v___x_385_; double v___x_386_; double v___x_387_; double v___x_388_; double v___x_389_; double v___x_390_; 
lean_inc_ref(v_x_381_);
v___x_383_ = lean_apply_1(v_x_381_, v_i_382_);
v___x_384_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___closed__0);
v___x_385_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___at___00TensorEngine_Ops_rmsnorm___at___00run_spec__4_spec__8(v_n_379_, v_x_381_);
v___x_386_ = lean_float_add(v___x_385_, v_eps_380_);
v___x_387_ = sqrt(v___x_386_);
v___x_388_ = lean_float_div(v___x_384_, v___x_387_);
v___x_389_ = lean_unbox_float(v___x_383_);
lean_dec_ref(v___x_383_);
v___x_390_ = lean_float_mul(v___x_389_, v___x_388_);
return v___x_390_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4___boxed(lean_object* v_n_391_, lean_object* v_eps_392_, lean_object* v_x_393_, lean_object* v_i_394_){
_start:
{
double v_eps_boxed_395_; double v_res_396_; lean_object* v_r_397_; 
v_eps_boxed_395_ = lean_unbox_float(v_eps_392_);
lean_dec_ref(v_eps_392_);
v_res_396_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4(v_n_391_, v_eps_boxed_395_, v_x_393_, v_i_394_);
v_r_397_ = lean_box_float(v_res_396_);
return v_r_397_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__4(lean_object* v_fst_398_, double v_fst_399_, lean_object* v_fst_400_, lean_object* v___y_401_){
_start:
{
double v___x_402_; 
v___x_402_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4(v_fst_398_, v_fst_399_, v_fst_400_, v___y_401_);
return v___x_402_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__4___boxed(lean_object* v_fst_403_, lean_object* v_fst_404_, lean_object* v_fst_405_, lean_object* v___y_406_){
_start:
{
double v_fst_7728__boxed_407_; double v_res_408_; lean_object* v_r_409_; 
v_fst_7728__boxed_407_ = lean_unbox_float(v_fst_404_);
lean_dec_ref(v_fst_404_);
v_res_408_ = lp_TensorEngine_run___lam__4(v_fst_403_, v_fst_7728__boxed_407_, v_fst_405_, v___y_406_);
v_r_409_ = lean_box_float(v_res_408_);
return v_r_409_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5(lean_object* v_n_410_, double v_eps_411_, lean_object* v_g_412_, lean_object* v_x_413_, lean_object* v_i_414_){
_start:
{
double v___x_415_; lean_object* v___x_416_; double v___x_417_; double v___x_418_; 
lean_inc(v_i_414_);
v___x_415_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___at___00run_spec__4(v_n_410_, v_eps_411_, v_x_413_, v_i_414_);
v___x_416_ = lean_apply_1(v_g_412_, v_i_414_);
v___x_417_ = lean_unbox_float(v___x_416_);
lean_dec_ref(v___x_416_);
v___x_418_ = lean_float_mul(v___x_415_, v___x_417_);
return v___x_418_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5___boxed(lean_object* v_n_419_, lean_object* v_eps_420_, lean_object* v_g_421_, lean_object* v_x_422_, lean_object* v_i_423_){
_start:
{
double v_eps_boxed_424_; double v_res_425_; lean_object* v_r_426_; 
v_eps_boxed_424_ = lean_unbox_float(v_eps_420_);
lean_dec_ref(v_eps_420_);
v_res_425_ = lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5(v_n_419_, v_eps_boxed_424_, v_g_421_, v_x_422_, v_i_423_);
v_r_426_ = lean_box_float(v_res_425_);
return v_r_426_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__5(lean_object* v_fst_427_, double v_fst_428_, lean_object* v_fst_429_, lean_object* v_fst_430_, lean_object* v___y_431_){
_start:
{
double v___x_432_; 
v___x_432_ = lp_TensorEngine_TensorEngine_Ops_rmsnormGain___at___00run_spec__5(v_fst_427_, v_fst_428_, v_fst_429_, v_fst_430_, v___y_431_);
return v___x_432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__5___boxed(lean_object* v_fst_433_, lean_object* v_fst_434_, lean_object* v_fst_435_, lean_object* v_fst_436_, lean_object* v___y_437_){
_start:
{
double v_fst_7750__boxed_438_; double v_res_439_; lean_object* v_r_440_; 
v_fst_7750__boxed_438_ = lean_unbox_float(v_fst_434_);
lean_dec_ref(v_fst_434_);
v_res_439_ = lp_TensorEngine_run___lam__5(v_fst_433_, v_fst_7750__boxed_438_, v_fst_435_, v_fst_436_, v___y_437_);
v_r_440_ = lean_box_float(v_res_439_);
return v_r_440_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0(lean_object* v_w_441_, lean_object* v_j_442_, lean_object* v_i_443_){
_start:
{
lean_object* v___x_444_; double v___x_445_; 
v___x_444_ = lean_apply_2(v_w_441_, v_i_443_, v_j_442_);
v___x_445_ = lean_unbox_float(v___x_444_);
lean_dec_ref(v___x_444_);
return v___x_445_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0___boxed(lean_object* v_w_446_, lean_object* v_j_447_, lean_object* v_i_448_){
_start:
{
double v_res_449_; lean_object* v_r_450_; 
v_res_449_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0(v_w_446_, v_j_447_, v_i_448_);
v_r_450_ = lean_box_float(v_res_449_);
return v_r_450_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg(lean_object* v_m_451_, double v_factor_452_, lean_object* v_w_453_, lean_object* v_x_454_, lean_object* v_j_455_){
_start:
{
lean_object* v___f_456_; double v___x_457_; double v___x_458_; 
v___f_456_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_456_, 0, v_w_453_);
lean_closure_set(v___f_456_, 1, v_j_455_);
v___x_457_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(v_m_451_, v_x_454_, v___f_456_);
v___x_458_ = lean_float_mul(v___x_457_, v_factor_452_);
return v___x_458_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg___boxed(lean_object* v_m_459_, lean_object* v_factor_460_, lean_object* v_w_461_, lean_object* v_x_462_, lean_object* v_j_463_){
_start:
{
double v_factor_boxed_464_; double v_res_465_; lean_object* v_r_466_; 
v_factor_boxed_464_ = lean_unbox_float(v_factor_460_);
lean_dec_ref(v_factor_460_);
v_res_465_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg(v_m_459_, v_factor_boxed_464_, v_w_461_, v_x_462_, v_j_463_);
v_r_466_ = lean_box_float(v_res_465_);
return v_r_466_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__6(lean_object* v_fst_467_, double v_fst_468_, lean_object* v_fst_469_, lean_object* v_fst_470_, lean_object* v___y_471_){
_start:
{
double v___x_472_; 
v___x_472_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg(v_fst_467_, v_fst_468_, v_fst_469_, v_fst_470_, v___y_471_);
return v___x_472_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__6___boxed(lean_object* v_fst_473_, lean_object* v_fst_474_, lean_object* v_fst_475_, lean_object* v_fst_476_, lean_object* v___y_477_){
_start:
{
double v_fst_7777__boxed_478_; double v_res_479_; lean_object* v_r_480_; 
v_fst_7777__boxed_478_ = lean_unbox_float(v_fst_474_);
lean_dec_ref(v_fst_474_);
v_res_479_ = lp_TensorEngine_run___lam__6(v_fst_473_, v_fst_7777__boxed_478_, v_fst_475_, v_fst_476_, v___y_477_);
v_r_480_ = lean_box_float(v_res_479_);
return v_r_480_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg(lean_object* v_n_481_, double v_factor_482_, lean_object* v_w_483_, lean_object* v_x_484_, lean_object* v_i_485_){
_start:
{
lean_object* v___x_486_; double v___x_487_; double v___x_488_; 
v___x_486_ = lean_apply_1(v_w_483_, v_i_485_);
v___x_487_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_contract___at___00run_spec__3_spec__6(v_n_481_, v___x_486_, v_x_484_);
v___x_488_ = lean_float_mul(v___x_487_, v_factor_482_);
return v___x_488_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg___boxed(lean_object* v_n_489_, lean_object* v_factor_490_, lean_object* v_w_491_, lean_object* v_x_492_, lean_object* v_i_493_){
_start:
{
double v_factor_boxed_494_; double v_res_495_; lean_object* v_r_496_; 
v_factor_boxed_494_ = lean_unbox_float(v_factor_490_);
lean_dec_ref(v_factor_490_);
v_res_495_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg(v_n_489_, v_factor_boxed_494_, v_w_491_, v_x_492_, v_i_493_);
v_r_496_ = lean_box_float(v_res_495_);
return v_r_496_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__7(lean_object* v_fst_497_, double v_fst_498_, lean_object* v_fst_499_, lean_object* v_fst_500_, lean_object* v___y_501_){
_start:
{
double v___x_502_; 
v___x_502_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg(v_fst_497_, v_fst_498_, v_fst_499_, v_fst_500_, v___y_501_);
return v___x_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__7___boxed(lean_object* v_fst_503_, lean_object* v_fst_504_, lean_object* v_fst_505_, lean_object* v_fst_506_, lean_object* v___y_507_){
_start:
{
double v_fst_7800__boxed_508_; double v_res_509_; lean_object* v_r_510_; 
v_fst_7800__boxed_508_ = lean_unbox_float(v_fst_504_);
lean_dec_ref(v_fst_504_);
v_res_509_ = lp_TensorEngine_run___lam__7(v_fst_503_, v_fst_7800__boxed_508_, v_fst_505_, v_fst_506_, v___y_507_);
v_r_510_ = lean_box_float(v_res_509_);
return v_r_510_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_520_, lean_object* v_a_521_){
_start:
{
lean_object* v___x_522_; uint8_t v___x_523_; 
v___x_522_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_523_ = lean_string_dec_eq(v_x_520_, v___x_522_);
if (v___x_523_ == 0)
{
lean_object* v___x_524_; uint8_t v___x_525_; 
v___x_524_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_525_ = lean_string_dec_eq(v_x_520_, v___x_524_);
if (v___x_525_ == 0)
{
lean_object* v___x_526_; uint8_t v___x_527_; 
v___x_526_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_527_ = lean_string_dec_eq(v_x_520_, v___x_526_);
if (v___x_527_ == 0)
{
lean_object* v___x_528_; uint8_t v___x_529_; 
v___x_528_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_529_ = lean_string_dec_eq(v_x_520_, v___x_528_);
if (v___x_529_ == 0)
{
lean_object* v___x_530_; uint8_t v___x_531_; 
v___x_530_ = ((lean_object*)(lp_TensorEngine_run___closed__4));
v___x_531_ = lean_string_dec_eq(v_x_520_, v___x_530_);
if (v___x_531_ == 0)
{
lean_object* v___x_532_; uint8_t v___x_533_; 
v___x_532_ = ((lean_object*)(lp_TensorEngine_run___closed__5));
v___x_533_ = lean_string_dec_eq(v_x_520_, v___x_532_);
if (v___x_533_ == 0)
{
lean_object* v___x_534_; uint8_t v___x_535_; 
v___x_534_ = ((lean_object*)(lp_TensorEngine_run___closed__6));
v___x_535_ = lean_string_dec_eq(v_x_520_, v___x_534_);
if (v___x_535_ == 0)
{
lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; 
lean_dec(v_a_521_);
v___x_536_ = ((lean_object*)(lp_TensorEngine_run___closed__7));
v___x_537_ = lean_string_append(v___x_536_, v_x_520_);
v___x_538_ = ((lean_object*)(lp_TensorEngine_run___closed__8));
v___x_539_ = lean_string_append(v___x_537_, v___x_538_);
v___x_540_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_540_, 0, v___x_539_);
return v___x_540_;
}
else
{
lean_object* v___x_541_; 
v___x_541_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_541_) == 0)
{
lean_object* v_a_542_; lean_object* v___x_544_; uint8_t v_isShared_545_; uint8_t v_isSharedCheck_549_; 
v_a_542_ = lean_ctor_get(v___x_541_, 0);
v_isSharedCheck_549_ = !lean_is_exclusive(v___x_541_);
if (v_isSharedCheck_549_ == 0)
{
v___x_544_ = v___x_541_;
v_isShared_545_ = v_isSharedCheck_549_;
goto v_resetjp_543_;
}
else
{
lean_inc(v_a_542_);
lean_dec(v___x_541_);
v___x_544_ = lean_box(0);
v_isShared_545_ = v_isSharedCheck_549_;
goto v_resetjp_543_;
}
v_resetjp_543_:
{
lean_object* v___x_547_; 
if (v_isShared_545_ == 0)
{
v___x_547_ = v___x_544_;
goto v_reusejp_546_;
}
else
{
lean_object* v_reuseFailAlloc_548_; 
v_reuseFailAlloc_548_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_548_, 0, v_a_542_);
v___x_547_ = v_reuseFailAlloc_548_;
goto v_reusejp_546_;
}
v_reusejp_546_:
{
return v___x_547_;
}
}
}
else
{
lean_object* v_a_550_; lean_object* v_fst_551_; lean_object* v_snd_552_; lean_object* v___x_553_; 
v_a_550_ = lean_ctor_get(v___x_541_, 0);
lean_inc(v_a_550_);
lean_dec_ref_known(v___x_541_, 1);
v_fst_551_ = lean_ctor_get(v_a_550_, 0);
lean_inc(v_fst_551_);
v_snd_552_ = lean_ctor_get(v_a_550_, 1);
lean_inc(v_snd_552_);
lean_dec(v_a_550_);
v___x_553_ = lp_TensorEngine_PrimCheck_nat(v_snd_552_);
if (lean_obj_tag(v___x_553_) == 0)
{
lean_object* v_a_554_; lean_object* v___x_556_; uint8_t v_isShared_557_; uint8_t v_isSharedCheck_561_; 
lean_dec(v_fst_551_);
v_a_554_ = lean_ctor_get(v___x_553_, 0);
v_isSharedCheck_561_ = !lean_is_exclusive(v___x_553_);
if (v_isSharedCheck_561_ == 0)
{
v___x_556_ = v___x_553_;
v_isShared_557_ = v_isSharedCheck_561_;
goto v_resetjp_555_;
}
else
{
lean_inc(v_a_554_);
lean_dec(v___x_553_);
v___x_556_ = lean_box(0);
v_isShared_557_ = v_isSharedCheck_561_;
goto v_resetjp_555_;
}
v_resetjp_555_:
{
lean_object* v___x_559_; 
if (v_isShared_557_ == 0)
{
v___x_559_ = v___x_556_;
goto v_reusejp_558_;
}
else
{
lean_object* v_reuseFailAlloc_560_; 
v_reuseFailAlloc_560_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_560_, 0, v_a_554_);
v___x_559_ = v_reuseFailAlloc_560_;
goto v_reusejp_558_;
}
v_reusejp_558_:
{
return v___x_559_;
}
}
}
else
{
lean_object* v_a_562_; lean_object* v_fst_563_; lean_object* v_snd_564_; lean_object* v___x_565_; 
v_a_562_ = lean_ctor_get(v___x_553_, 0);
lean_inc(v_a_562_);
lean_dec_ref_known(v___x_553_, 1);
v_fst_563_ = lean_ctor_get(v_a_562_, 0);
lean_inc(v_fst_563_);
v_snd_564_ = lean_ctor_get(v_a_562_, 1);
lean_inc(v_snd_564_);
lean_dec(v_a_562_);
v___x_565_ = lp_TensorEngine_PrimCheck_float(v_snd_564_);
if (lean_obj_tag(v___x_565_) == 0)
{
lean_object* v_a_566_; lean_object* v___x_568_; uint8_t v_isShared_569_; uint8_t v_isSharedCheck_573_; 
lean_dec(v_fst_563_);
lean_dec(v_fst_551_);
v_a_566_ = lean_ctor_get(v___x_565_, 0);
v_isSharedCheck_573_ = !lean_is_exclusive(v___x_565_);
if (v_isSharedCheck_573_ == 0)
{
v___x_568_ = v___x_565_;
v_isShared_569_ = v_isSharedCheck_573_;
goto v_resetjp_567_;
}
else
{
lean_inc(v_a_566_);
lean_dec(v___x_565_);
v___x_568_ = lean_box(0);
v_isShared_569_ = v_isSharedCheck_573_;
goto v_resetjp_567_;
}
v_resetjp_567_:
{
lean_object* v___x_571_; 
if (v_isShared_569_ == 0)
{
v___x_571_ = v___x_568_;
goto v_reusejp_570_;
}
else
{
lean_object* v_reuseFailAlloc_572_; 
v_reuseFailAlloc_572_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_572_, 0, v_a_566_);
v___x_571_ = v_reuseFailAlloc_572_;
goto v_reusejp_570_;
}
v_reusejp_570_:
{
return v___x_571_;
}
}
}
else
{
lean_object* v_a_574_; lean_object* v_fst_575_; lean_object* v_snd_576_; lean_object* v___x_577_; lean_object* v___x_578_; 
v_a_574_ = lean_ctor_get(v___x_565_, 0);
lean_inc(v_a_574_);
lean_dec_ref_known(v___x_565_, 1);
v_fst_575_ = lean_ctor_get(v_a_574_, 0);
lean_inc(v_fst_575_);
v_snd_576_ = lean_ctor_get(v_a_574_, 1);
lean_inc(v_snd_576_);
lean_dec(v_a_574_);
v___x_577_ = lean_nat_add(v_fst_563_, v_fst_563_);
lean_inc(v___x_577_);
v___x_578_ = lp_TensorEngine_PrimCheck_matrix(v_fst_551_, v___x_577_, v_snd_576_);
if (lean_obj_tag(v___x_578_) == 0)
{
lean_object* v_a_579_; lean_object* v___x_581_; uint8_t v_isShared_582_; uint8_t v_isSharedCheck_586_; 
lean_dec(v___x_577_);
lean_dec(v_fst_575_);
lean_dec(v_fst_563_);
lean_dec(v_fst_551_);
v_a_579_ = lean_ctor_get(v___x_578_, 0);
v_isSharedCheck_586_ = !lean_is_exclusive(v___x_578_);
if (v_isSharedCheck_586_ == 0)
{
v___x_581_ = v___x_578_;
v_isShared_582_ = v_isSharedCheck_586_;
goto v_resetjp_580_;
}
else
{
lean_inc(v_a_579_);
lean_dec(v___x_578_);
v___x_581_ = lean_box(0);
v_isShared_582_ = v_isSharedCheck_586_;
goto v_resetjp_580_;
}
v_resetjp_580_:
{
lean_object* v___x_584_; 
if (v_isShared_582_ == 0)
{
v___x_584_ = v___x_581_;
goto v_reusejp_583_;
}
else
{
lean_object* v_reuseFailAlloc_585_; 
v_reuseFailAlloc_585_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_585_, 0, v_a_579_);
v___x_584_ = v_reuseFailAlloc_585_;
goto v_reusejp_583_;
}
v_reusejp_583_:
{
return v___x_584_;
}
}
}
else
{
lean_object* v_a_587_; lean_object* v___x_589_; uint8_t v_isShared_590_; uint8_t v_isSharedCheck_605_; 
v_a_587_ = lean_ctor_get(v___x_578_, 0);
v_isSharedCheck_605_ = !lean_is_exclusive(v___x_578_);
if (v_isSharedCheck_605_ == 0)
{
v___x_589_ = v___x_578_;
v_isShared_590_ = v_isSharedCheck_605_;
goto v_resetjp_588_;
}
else
{
lean_inc(v_a_587_);
lean_dec(v___x_578_);
v___x_589_ = lean_box(0);
v_isShared_590_ = v_isSharedCheck_605_;
goto v_resetjp_588_;
}
v_resetjp_588_:
{
lean_object* v_fst_591_; lean_object* v_snd_592_; lean_object* v___x_594_; uint8_t v_isShared_595_; uint8_t v_isSharedCheck_604_; 
v_fst_591_ = lean_ctor_get(v_a_587_, 0);
v_snd_592_ = lean_ctor_get(v_a_587_, 1);
v_isSharedCheck_604_ = !lean_is_exclusive(v_a_587_);
if (v_isSharedCheck_604_ == 0)
{
v___x_594_ = v_a_587_;
v_isShared_595_ = v_isSharedCheck_604_;
goto v_resetjp_593_;
}
else
{
lean_inc(v_snd_592_);
lean_inc(v_fst_591_);
lean_dec(v_a_587_);
v___x_594_ = lean_box(0);
v_isShared_595_ = v_isSharedCheck_604_;
goto v_resetjp_593_;
}
v_resetjp_593_:
{
lean_object* v___f_596_; lean_object* v___x_597_; lean_object* v___x_599_; 
v___f_596_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 5, 3);
lean_closure_set(v___f_596_, 0, v_fst_591_);
lean_closure_set(v___f_596_, 1, v_fst_575_);
lean_closure_set(v___f_596_, 2, v_fst_563_);
v___x_597_ = lp_TensorEngine_PrimCheck_flatten(v_fst_551_, v___x_577_, v___f_596_);
if (v_isShared_595_ == 0)
{
lean_ctor_set(v___x_594_, 0, v___x_597_);
v___x_599_ = v___x_594_;
goto v_reusejp_598_;
}
else
{
lean_object* v_reuseFailAlloc_603_; 
v_reuseFailAlloc_603_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_603_, 0, v___x_597_);
lean_ctor_set(v_reuseFailAlloc_603_, 1, v_snd_592_);
v___x_599_ = v_reuseFailAlloc_603_;
goto v_reusejp_598_;
}
v_reusejp_598_:
{
lean_object* v___x_601_; 
if (v_isShared_590_ == 0)
{
lean_ctor_set(v___x_589_, 0, v___x_599_);
v___x_601_ = v___x_589_;
goto v_reusejp_600_;
}
else
{
lean_object* v_reuseFailAlloc_602_; 
v_reuseFailAlloc_602_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_602_, 0, v___x_599_);
v___x_601_ = v_reuseFailAlloc_602_;
goto v_reusejp_600_;
}
v_reusejp_600_:
{
return v___x_601_;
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
lean_object* v___x_606_; 
v___x_606_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_606_) == 0)
{
lean_object* v_a_607_; lean_object* v___x_609_; uint8_t v_isShared_610_; uint8_t v_isSharedCheck_614_; 
v_a_607_ = lean_ctor_get(v___x_606_, 0);
v_isSharedCheck_614_ = !lean_is_exclusive(v___x_606_);
if (v_isSharedCheck_614_ == 0)
{
v___x_609_ = v___x_606_;
v_isShared_610_ = v_isSharedCheck_614_;
goto v_resetjp_608_;
}
else
{
lean_inc(v_a_607_);
lean_dec(v___x_606_);
v___x_609_ = lean_box(0);
v_isShared_610_ = v_isSharedCheck_614_;
goto v_resetjp_608_;
}
v_resetjp_608_:
{
lean_object* v___x_612_; 
if (v_isShared_610_ == 0)
{
v___x_612_ = v___x_609_;
goto v_reusejp_611_;
}
else
{
lean_object* v_reuseFailAlloc_613_; 
v_reuseFailAlloc_613_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_613_, 0, v_a_607_);
v___x_612_ = v_reuseFailAlloc_613_;
goto v_reusejp_611_;
}
v_reusejp_611_:
{
return v___x_612_;
}
}
}
else
{
lean_object* v_a_615_; lean_object* v_fst_616_; lean_object* v_snd_617_; lean_object* v___x_618_; 
v_a_615_ = lean_ctor_get(v___x_606_, 0);
lean_inc(v_a_615_);
lean_dec_ref_known(v___x_606_, 1);
v_fst_616_ = lean_ctor_get(v_a_615_, 0);
lean_inc(v_fst_616_);
v_snd_617_ = lean_ctor_get(v_a_615_, 1);
lean_inc(v_snd_617_);
lean_dec(v_a_615_);
v___x_618_ = lp_TensorEngine_PrimCheck_nat(v_snd_617_);
if (lean_obj_tag(v___x_618_) == 0)
{
lean_object* v_a_619_; lean_object* v___x_621_; uint8_t v_isShared_622_; uint8_t v_isSharedCheck_626_; 
lean_dec(v_fst_616_);
v_a_619_ = lean_ctor_get(v___x_618_, 0);
v_isSharedCheck_626_ = !lean_is_exclusive(v___x_618_);
if (v_isSharedCheck_626_ == 0)
{
v___x_621_ = v___x_618_;
v_isShared_622_ = v_isSharedCheck_626_;
goto v_resetjp_620_;
}
else
{
lean_inc(v_a_619_);
lean_dec(v___x_618_);
v___x_621_ = lean_box(0);
v_isShared_622_ = v_isSharedCheck_626_;
goto v_resetjp_620_;
}
v_resetjp_620_:
{
lean_object* v___x_624_; 
if (v_isShared_622_ == 0)
{
v___x_624_ = v___x_621_;
goto v_reusejp_623_;
}
else
{
lean_object* v_reuseFailAlloc_625_; 
v_reuseFailAlloc_625_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_625_, 0, v_a_619_);
v___x_624_ = v_reuseFailAlloc_625_;
goto v_reusejp_623_;
}
v_reusejp_623_:
{
return v___x_624_;
}
}
}
else
{
lean_object* v_a_627_; lean_object* v_fst_628_; lean_object* v_snd_629_; lean_object* v___x_630_; 
v_a_627_ = lean_ctor_get(v___x_618_, 0);
lean_inc(v_a_627_);
lean_dec_ref_known(v___x_618_, 1);
v_fst_628_ = lean_ctor_get(v_a_627_, 0);
lean_inc(v_fst_628_);
v_snd_629_ = lean_ctor_get(v_a_627_, 1);
lean_inc(v_snd_629_);
lean_dec(v_a_627_);
v___x_630_ = lp_TensorEngine_PrimCheck_nat(v_snd_629_);
if (lean_obj_tag(v___x_630_) == 0)
{
lean_object* v_a_631_; lean_object* v___x_633_; uint8_t v_isShared_634_; uint8_t v_isSharedCheck_638_; 
lean_dec(v_fst_628_);
lean_dec(v_fst_616_);
v_a_631_ = lean_ctor_get(v___x_630_, 0);
v_isSharedCheck_638_ = !lean_is_exclusive(v___x_630_);
if (v_isSharedCheck_638_ == 0)
{
v___x_633_ = v___x_630_;
v_isShared_634_ = v_isSharedCheck_638_;
goto v_resetjp_632_;
}
else
{
lean_inc(v_a_631_);
lean_dec(v___x_630_);
v___x_633_ = lean_box(0);
v_isShared_634_ = v_isSharedCheck_638_;
goto v_resetjp_632_;
}
v_resetjp_632_:
{
lean_object* v___x_636_; 
if (v_isShared_634_ == 0)
{
v___x_636_ = v___x_633_;
goto v_reusejp_635_;
}
else
{
lean_object* v_reuseFailAlloc_637_; 
v_reuseFailAlloc_637_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_637_, 0, v_a_631_);
v___x_636_ = v_reuseFailAlloc_637_;
goto v_reusejp_635_;
}
v_reusejp_635_:
{
return v___x_636_;
}
}
}
else
{
lean_object* v_a_639_; lean_object* v_fst_640_; lean_object* v_snd_641_; lean_object* v___x_642_; 
v_a_639_ = lean_ctor_get(v___x_630_, 0);
lean_inc(v_a_639_);
lean_dec_ref_known(v___x_630_, 1);
v_fst_640_ = lean_ctor_get(v_a_639_, 0);
lean_inc(v_fst_640_);
v_snd_641_ = lean_ctor_get(v_a_639_, 1);
lean_inc(v_snd_641_);
lean_dec(v_a_639_);
lean_inc(v_fst_628_);
v___x_642_ = lp_TensorEngine_PrimCheck_matrix(v_fst_616_, v_fst_628_, v_snd_641_);
if (lean_obj_tag(v___x_642_) == 0)
{
lean_object* v_a_643_; lean_object* v___x_645_; uint8_t v_isShared_646_; uint8_t v_isSharedCheck_650_; 
lean_dec(v_fst_640_);
lean_dec(v_fst_628_);
lean_dec(v_fst_616_);
v_a_643_ = lean_ctor_get(v___x_642_, 0);
v_isSharedCheck_650_ = !lean_is_exclusive(v___x_642_);
if (v_isSharedCheck_650_ == 0)
{
v___x_645_ = v___x_642_;
v_isShared_646_ = v_isSharedCheck_650_;
goto v_resetjp_644_;
}
else
{
lean_inc(v_a_643_);
lean_dec(v___x_642_);
v___x_645_ = lean_box(0);
v_isShared_646_ = v_isSharedCheck_650_;
goto v_resetjp_644_;
}
v_resetjp_644_:
{
lean_object* v___x_648_; 
if (v_isShared_646_ == 0)
{
v___x_648_ = v___x_645_;
goto v_reusejp_647_;
}
else
{
lean_object* v_reuseFailAlloc_649_; 
v_reuseFailAlloc_649_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_649_, 0, v_a_643_);
v___x_648_ = v_reuseFailAlloc_649_;
goto v_reusejp_647_;
}
v_reusejp_647_:
{
return v___x_648_;
}
}
}
else
{
lean_object* v_a_651_; lean_object* v_fst_652_; lean_object* v_snd_653_; lean_object* v___x_654_; 
v_a_651_ = lean_ctor_get(v___x_642_, 0);
lean_inc(v_a_651_);
lean_dec_ref_known(v___x_642_, 1);
v_fst_652_ = lean_ctor_get(v_a_651_, 0);
lean_inc(v_fst_652_);
v_snd_653_ = lean_ctor_get(v_a_651_, 1);
lean_inc(v_snd_653_);
lean_dec(v_a_651_);
lean_inc(v_fst_640_);
v___x_654_ = lp_TensorEngine_PrimCheck_matrix(v_fst_628_, v_fst_640_, v_snd_653_);
if (lean_obj_tag(v___x_654_) == 0)
{
lean_object* v_a_655_; lean_object* v___x_657_; uint8_t v_isShared_658_; uint8_t v_isSharedCheck_662_; 
lean_dec(v_fst_652_);
lean_dec(v_fst_640_);
lean_dec(v_fst_628_);
lean_dec(v_fst_616_);
v_a_655_ = lean_ctor_get(v___x_654_, 0);
v_isSharedCheck_662_ = !lean_is_exclusive(v___x_654_);
if (v_isSharedCheck_662_ == 0)
{
v___x_657_ = v___x_654_;
v_isShared_658_ = v_isSharedCheck_662_;
goto v_resetjp_656_;
}
else
{
lean_inc(v_a_655_);
lean_dec(v___x_654_);
v___x_657_ = lean_box(0);
v_isShared_658_ = v_isSharedCheck_662_;
goto v_resetjp_656_;
}
v_resetjp_656_:
{
lean_object* v___x_660_; 
if (v_isShared_658_ == 0)
{
v___x_660_ = v___x_657_;
goto v_reusejp_659_;
}
else
{
lean_object* v_reuseFailAlloc_661_; 
v_reuseFailAlloc_661_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_661_, 0, v_a_655_);
v___x_660_ = v_reuseFailAlloc_661_;
goto v_reusejp_659_;
}
v_reusejp_659_:
{
return v___x_660_;
}
}
}
else
{
lean_object* v_a_663_; lean_object* v___x_665_; uint8_t v_isShared_666_; uint8_t v_isSharedCheck_681_; 
v_a_663_ = lean_ctor_get(v___x_654_, 0);
v_isSharedCheck_681_ = !lean_is_exclusive(v___x_654_);
if (v_isSharedCheck_681_ == 0)
{
v___x_665_ = v___x_654_;
v_isShared_666_ = v_isSharedCheck_681_;
goto v_resetjp_664_;
}
else
{
lean_inc(v_a_663_);
lean_dec(v___x_654_);
v___x_665_ = lean_box(0);
v_isShared_666_ = v_isSharedCheck_681_;
goto v_resetjp_664_;
}
v_resetjp_664_:
{
lean_object* v_fst_667_; lean_object* v_snd_668_; lean_object* v___x_670_; uint8_t v_isShared_671_; uint8_t v_isSharedCheck_680_; 
v_fst_667_ = lean_ctor_get(v_a_663_, 0);
v_snd_668_ = lean_ctor_get(v_a_663_, 1);
v_isSharedCheck_680_ = !lean_is_exclusive(v_a_663_);
if (v_isSharedCheck_680_ == 0)
{
v___x_670_ = v_a_663_;
v_isShared_671_ = v_isSharedCheck_680_;
goto v_resetjp_669_;
}
else
{
lean_inc(v_snd_668_);
lean_inc(v_fst_667_);
lean_dec(v_a_663_);
v___x_670_ = lean_box(0);
v_isShared_671_ = v_isSharedCheck_680_;
goto v_resetjp_669_;
}
v_resetjp_669_:
{
lean_object* v___f_672_; lean_object* v___x_673_; lean_object* v___x_675_; 
v___f_672_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__1___boxed), 5, 3);
lean_closure_set(v___f_672_, 0, v_fst_628_);
lean_closure_set(v___f_672_, 1, v_fst_652_);
lean_closure_set(v___f_672_, 2, v_fst_667_);
v___x_673_ = lp_TensorEngine_PrimCheck_flatten(v_fst_616_, v_fst_640_, v___f_672_);
if (v_isShared_671_ == 0)
{
lean_ctor_set(v___x_670_, 0, v___x_673_);
v___x_675_ = v___x_670_;
goto v_reusejp_674_;
}
else
{
lean_object* v_reuseFailAlloc_679_; 
v_reuseFailAlloc_679_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_679_, 0, v___x_673_);
lean_ctor_set(v_reuseFailAlloc_679_, 1, v_snd_668_);
v___x_675_ = v_reuseFailAlloc_679_;
goto v_reusejp_674_;
}
v_reusejp_674_:
{
lean_object* v___x_677_; 
if (v_isShared_666_ == 0)
{
lean_ctor_set(v___x_665_, 0, v___x_675_);
v___x_677_ = v___x_665_;
goto v_reusejp_676_;
}
else
{
lean_object* v_reuseFailAlloc_678_; 
v_reuseFailAlloc_678_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_678_, 0, v___x_675_);
v___x_677_ = v_reuseFailAlloc_678_;
goto v_reusejp_676_;
}
v_reusejp_676_:
{
return v___x_677_;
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
lean_object* v___x_682_; 
v___x_682_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_682_) == 0)
{
lean_object* v_a_683_; lean_object* v___x_685_; uint8_t v_isShared_686_; uint8_t v_isSharedCheck_690_; 
v_a_683_ = lean_ctor_get(v___x_682_, 0);
v_isSharedCheck_690_ = !lean_is_exclusive(v___x_682_);
if (v_isSharedCheck_690_ == 0)
{
v___x_685_ = v___x_682_;
v_isShared_686_ = v_isSharedCheck_690_;
goto v_resetjp_684_;
}
else
{
lean_inc(v_a_683_);
lean_dec(v___x_682_);
v___x_685_ = lean_box(0);
v_isShared_686_ = v_isSharedCheck_690_;
goto v_resetjp_684_;
}
v_resetjp_684_:
{
lean_object* v___x_688_; 
if (v_isShared_686_ == 0)
{
v___x_688_ = v___x_685_;
goto v_reusejp_687_;
}
else
{
lean_object* v_reuseFailAlloc_689_; 
v_reuseFailAlloc_689_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_689_, 0, v_a_683_);
v___x_688_ = v_reuseFailAlloc_689_;
goto v_reusejp_687_;
}
v_reusejp_687_:
{
return v___x_688_;
}
}
}
else
{
lean_object* v_a_691_; lean_object* v_fst_692_; lean_object* v_snd_693_; lean_object* v___x_694_; 
v_a_691_ = lean_ctor_get(v___x_682_, 0);
lean_inc(v_a_691_);
lean_dec_ref_known(v___x_682_, 1);
v_fst_692_ = lean_ctor_get(v_a_691_, 0);
lean_inc_n(v_fst_692_, 2);
v_snd_693_ = lean_ctor_get(v_a_691_, 1);
lean_inc(v_snd_693_);
lean_dec(v_a_691_);
v___x_694_ = lp_TensorEngine_PrimCheck_matrix(v_fst_692_, v_fst_692_, v_snd_693_);
if (lean_obj_tag(v___x_694_) == 0)
{
lean_object* v_a_695_; lean_object* v___x_697_; uint8_t v_isShared_698_; uint8_t v_isSharedCheck_702_; 
lean_dec(v_fst_692_);
v_a_695_ = lean_ctor_get(v___x_694_, 0);
v_isSharedCheck_702_ = !lean_is_exclusive(v___x_694_);
if (v_isSharedCheck_702_ == 0)
{
v___x_697_ = v___x_694_;
v_isShared_698_ = v_isSharedCheck_702_;
goto v_resetjp_696_;
}
else
{
lean_inc(v_a_695_);
lean_dec(v___x_694_);
v___x_697_ = lean_box(0);
v_isShared_698_ = v_isSharedCheck_702_;
goto v_resetjp_696_;
}
v_resetjp_696_:
{
lean_object* v___x_700_; 
if (v_isShared_698_ == 0)
{
v___x_700_ = v___x_697_;
goto v_reusejp_699_;
}
else
{
lean_object* v_reuseFailAlloc_701_; 
v_reuseFailAlloc_701_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_701_, 0, v_a_695_);
v___x_700_ = v_reuseFailAlloc_701_;
goto v_reusejp_699_;
}
v_reusejp_699_:
{
return v___x_700_;
}
}
}
else
{
lean_object* v_a_703_; lean_object* v___x_705_; uint8_t v_isShared_706_; uint8_t v_isSharedCheck_721_; 
v_a_703_ = lean_ctor_get(v___x_694_, 0);
v_isSharedCheck_721_ = !lean_is_exclusive(v___x_694_);
if (v_isSharedCheck_721_ == 0)
{
v___x_705_ = v___x_694_;
v_isShared_706_ = v_isSharedCheck_721_;
goto v_resetjp_704_;
}
else
{
lean_inc(v_a_703_);
lean_dec(v___x_694_);
v___x_705_ = lean_box(0);
v_isShared_706_ = v_isSharedCheck_721_;
goto v_resetjp_704_;
}
v_resetjp_704_:
{
lean_object* v_fst_707_; lean_object* v_snd_708_; lean_object* v___x_710_; uint8_t v_isShared_711_; uint8_t v_isSharedCheck_720_; 
v_fst_707_ = lean_ctor_get(v_a_703_, 0);
v_snd_708_ = lean_ctor_get(v_a_703_, 1);
v_isSharedCheck_720_ = !lean_is_exclusive(v_a_703_);
if (v_isSharedCheck_720_ == 0)
{
v___x_710_ = v_a_703_;
v_isShared_711_ = v_isSharedCheck_720_;
goto v_resetjp_709_;
}
else
{
lean_inc(v_snd_708_);
lean_inc(v_fst_707_);
lean_dec(v_a_703_);
v___x_710_ = lean_box(0);
v_isShared_711_ = v_isSharedCheck_720_;
goto v_resetjp_709_;
}
v_resetjp_709_:
{
lean_object* v___f_712_; lean_object* v___x_713_; lean_object* v___x_715_; 
lean_inc_n(v_fst_692_, 2);
v___f_712_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__2___boxed), 4, 2);
lean_closure_set(v___f_712_, 0, v_fst_692_);
lean_closure_set(v___f_712_, 1, v_fst_707_);
v___x_713_ = lp_TensorEngine_PrimCheck_flatten(v_fst_692_, v_fst_692_, v___f_712_);
if (v_isShared_711_ == 0)
{
lean_ctor_set(v___x_710_, 0, v___x_713_);
v___x_715_ = v___x_710_;
goto v_reusejp_714_;
}
else
{
lean_object* v_reuseFailAlloc_719_; 
v_reuseFailAlloc_719_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_719_, 0, v___x_713_);
lean_ctor_set(v_reuseFailAlloc_719_, 1, v_snd_708_);
v___x_715_ = v_reuseFailAlloc_719_;
goto v_reusejp_714_;
}
v_reusejp_714_:
{
lean_object* v___x_717_; 
if (v_isShared_706_ == 0)
{
lean_ctor_set(v___x_705_, 0, v___x_715_);
v___x_717_ = v___x_705_;
goto v_reusejp_716_;
}
else
{
lean_object* v_reuseFailAlloc_718_; 
v_reuseFailAlloc_718_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_718_, 0, v___x_715_);
v___x_717_ = v_reuseFailAlloc_718_;
goto v_reusejp_716_;
}
v_reusejp_716_:
{
return v___x_717_;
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
lean_object* v___x_722_; 
v___x_722_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_722_) == 0)
{
lean_object* v_a_723_; lean_object* v___x_725_; uint8_t v_isShared_726_; uint8_t v_isSharedCheck_730_; 
v_a_723_ = lean_ctor_get(v___x_722_, 0);
v_isSharedCheck_730_ = !lean_is_exclusive(v___x_722_);
if (v_isSharedCheck_730_ == 0)
{
v___x_725_ = v___x_722_;
v_isShared_726_ = v_isSharedCheck_730_;
goto v_resetjp_724_;
}
else
{
lean_inc(v_a_723_);
lean_dec(v___x_722_);
v___x_725_ = lean_box(0);
v_isShared_726_ = v_isSharedCheck_730_;
goto v_resetjp_724_;
}
v_resetjp_724_:
{
lean_object* v___x_728_; 
if (v_isShared_726_ == 0)
{
v___x_728_ = v___x_725_;
goto v_reusejp_727_;
}
else
{
lean_object* v_reuseFailAlloc_729_; 
v_reuseFailAlloc_729_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_729_, 0, v_a_723_);
v___x_728_ = v_reuseFailAlloc_729_;
goto v_reusejp_727_;
}
v_reusejp_727_:
{
return v___x_728_;
}
}
}
else
{
lean_object* v_a_731_; lean_object* v_fst_732_; lean_object* v_snd_733_; lean_object* v___x_734_; 
v_a_731_ = lean_ctor_get(v___x_722_, 0);
lean_inc(v_a_731_);
lean_dec_ref_known(v___x_722_, 1);
v_fst_732_ = lean_ctor_get(v_a_731_, 0);
lean_inc(v_fst_732_);
v_snd_733_ = lean_ctor_get(v_a_731_, 1);
lean_inc(v_snd_733_);
lean_dec(v_a_731_);
v___x_734_ = lp_TensorEngine_PrimCheck_nat(v_snd_733_);
if (lean_obj_tag(v___x_734_) == 0)
{
lean_object* v_a_735_; lean_object* v___x_737_; uint8_t v_isShared_738_; uint8_t v_isSharedCheck_742_; 
lean_dec(v_fst_732_);
v_a_735_ = lean_ctor_get(v___x_734_, 0);
v_isSharedCheck_742_ = !lean_is_exclusive(v___x_734_);
if (v_isSharedCheck_742_ == 0)
{
v___x_737_ = v___x_734_;
v_isShared_738_ = v_isSharedCheck_742_;
goto v_resetjp_736_;
}
else
{
lean_inc(v_a_735_);
lean_dec(v___x_734_);
v___x_737_ = lean_box(0);
v_isShared_738_ = v_isSharedCheck_742_;
goto v_resetjp_736_;
}
v_resetjp_736_:
{
lean_object* v___x_740_; 
if (v_isShared_738_ == 0)
{
v___x_740_ = v___x_737_;
goto v_reusejp_739_;
}
else
{
lean_object* v_reuseFailAlloc_741_; 
v_reuseFailAlloc_741_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_741_, 0, v_a_735_);
v___x_740_ = v_reuseFailAlloc_741_;
goto v_reusejp_739_;
}
v_reusejp_739_:
{
return v___x_740_;
}
}
}
else
{
lean_object* v_a_743_; lean_object* v_fst_744_; lean_object* v_snd_745_; lean_object* v___x_746_; 
v_a_743_ = lean_ctor_get(v___x_734_, 0);
lean_inc(v_a_743_);
lean_dec_ref_known(v___x_734_, 1);
v_fst_744_ = lean_ctor_get(v_a_743_, 0);
lean_inc(v_fst_744_);
v_snd_745_ = lean_ctor_get(v_a_743_, 1);
lean_inc(v_snd_745_);
lean_dec(v_a_743_);
v___x_746_ = lp_TensorEngine_PrimCheck_nat(v_snd_745_);
if (lean_obj_tag(v___x_746_) == 0)
{
lean_object* v_a_747_; lean_object* v___x_749_; uint8_t v_isShared_750_; uint8_t v_isSharedCheck_754_; 
lean_dec(v_fst_744_);
lean_dec(v_fst_732_);
v_a_747_ = lean_ctor_get(v___x_746_, 0);
v_isSharedCheck_754_ = !lean_is_exclusive(v___x_746_);
if (v_isSharedCheck_754_ == 0)
{
v___x_749_ = v___x_746_;
v_isShared_750_ = v_isSharedCheck_754_;
goto v_resetjp_748_;
}
else
{
lean_inc(v_a_747_);
lean_dec(v___x_746_);
v___x_749_ = lean_box(0);
v_isShared_750_ = v_isSharedCheck_754_;
goto v_resetjp_748_;
}
v_resetjp_748_:
{
lean_object* v___x_752_; 
if (v_isShared_750_ == 0)
{
v___x_752_ = v___x_749_;
goto v_reusejp_751_;
}
else
{
lean_object* v_reuseFailAlloc_753_; 
v_reuseFailAlloc_753_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_753_, 0, v_a_747_);
v___x_752_ = v_reuseFailAlloc_753_;
goto v_reusejp_751_;
}
v_reusejp_751_:
{
return v___x_752_;
}
}
}
else
{
lean_object* v_a_755_; lean_object* v_fst_756_; lean_object* v_snd_757_; lean_object* v___x_758_; 
v_a_755_ = lean_ctor_get(v___x_746_, 0);
lean_inc(v_a_755_);
lean_dec_ref_known(v___x_746_, 1);
v_fst_756_ = lean_ctor_get(v_a_755_, 0);
lean_inc(v_fst_756_);
v_snd_757_ = lean_ctor_get(v_a_755_, 1);
lean_inc(v_snd_757_);
lean_dec(v_a_755_);
v___x_758_ = lp_TensorEngine_PrimCheck_float(v_snd_757_);
if (lean_obj_tag(v___x_758_) == 0)
{
lean_object* v_a_759_; lean_object* v___x_761_; uint8_t v_isShared_762_; uint8_t v_isSharedCheck_766_; 
lean_dec(v_fst_756_);
lean_dec(v_fst_744_);
lean_dec(v_fst_732_);
v_a_759_ = lean_ctor_get(v___x_758_, 0);
v_isSharedCheck_766_ = !lean_is_exclusive(v___x_758_);
if (v_isSharedCheck_766_ == 0)
{
v___x_761_ = v___x_758_;
v_isShared_762_ = v_isSharedCheck_766_;
goto v_resetjp_760_;
}
else
{
lean_inc(v_a_759_);
lean_dec(v___x_758_);
v___x_761_ = lean_box(0);
v_isShared_762_ = v_isSharedCheck_766_;
goto v_resetjp_760_;
}
v_resetjp_760_:
{
lean_object* v___x_764_; 
if (v_isShared_762_ == 0)
{
v___x_764_ = v___x_761_;
goto v_reusejp_763_;
}
else
{
lean_object* v_reuseFailAlloc_765_; 
v_reuseFailAlloc_765_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_765_, 0, v_a_759_);
v___x_764_ = v_reuseFailAlloc_765_;
goto v_reusejp_763_;
}
v_reusejp_763_:
{
return v___x_764_;
}
}
}
else
{
lean_object* v_a_767_; lean_object* v_fst_768_; lean_object* v_snd_769_; lean_object* v___x_770_; 
v_a_767_ = lean_ctor_get(v___x_758_, 0);
lean_inc(v_a_767_);
lean_dec_ref_known(v___x_758_, 1);
v_fst_768_ = lean_ctor_get(v_a_767_, 0);
lean_inc(v_fst_768_);
v_snd_769_ = lean_ctor_get(v_a_767_, 1);
lean_inc(v_snd_769_);
lean_dec(v_a_767_);
lean_inc(v_fst_756_);
v___x_770_ = lp_TensorEngine_PrimCheck_matrix(v_fst_732_, v_fst_756_, v_snd_769_);
if (lean_obj_tag(v___x_770_) == 0)
{
lean_object* v_a_771_; lean_object* v___x_773_; uint8_t v_isShared_774_; uint8_t v_isSharedCheck_778_; 
lean_dec(v_fst_768_);
lean_dec(v_fst_756_);
lean_dec(v_fst_744_);
lean_dec(v_fst_732_);
v_a_771_ = lean_ctor_get(v___x_770_, 0);
v_isSharedCheck_778_ = !lean_is_exclusive(v___x_770_);
if (v_isSharedCheck_778_ == 0)
{
v___x_773_ = v___x_770_;
v_isShared_774_ = v_isSharedCheck_778_;
goto v_resetjp_772_;
}
else
{
lean_inc(v_a_771_);
lean_dec(v___x_770_);
v___x_773_ = lean_box(0);
v_isShared_774_ = v_isSharedCheck_778_;
goto v_resetjp_772_;
}
v_resetjp_772_:
{
lean_object* v___x_776_; 
if (v_isShared_774_ == 0)
{
v___x_776_ = v___x_773_;
goto v_reusejp_775_;
}
else
{
lean_object* v_reuseFailAlloc_777_; 
v_reuseFailAlloc_777_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_777_, 0, v_a_771_);
v___x_776_ = v_reuseFailAlloc_777_;
goto v_reusejp_775_;
}
v_reusejp_775_:
{
return v___x_776_;
}
}
}
else
{
lean_object* v_a_779_; lean_object* v_fst_780_; lean_object* v_snd_781_; lean_object* v___x_782_; 
v_a_779_ = lean_ctor_get(v___x_770_, 0);
lean_inc(v_a_779_);
lean_dec_ref_known(v___x_770_, 1);
v_fst_780_ = lean_ctor_get(v_a_779_, 0);
lean_inc(v_fst_780_);
v_snd_781_ = lean_ctor_get(v_a_779_, 1);
lean_inc(v_snd_781_);
lean_dec(v_a_779_);
lean_inc(v_fst_756_);
v___x_782_ = lp_TensorEngine_PrimCheck_matrix(v_fst_744_, v_fst_756_, v_snd_781_);
if (lean_obj_tag(v___x_782_) == 0)
{
lean_object* v_a_783_; lean_object* v___x_785_; uint8_t v_isShared_786_; uint8_t v_isSharedCheck_790_; 
lean_dec(v_fst_780_);
lean_dec(v_fst_768_);
lean_dec(v_fst_756_);
lean_dec(v_fst_744_);
lean_dec(v_fst_732_);
v_a_783_ = lean_ctor_get(v___x_782_, 0);
v_isSharedCheck_790_ = !lean_is_exclusive(v___x_782_);
if (v_isSharedCheck_790_ == 0)
{
v___x_785_ = v___x_782_;
v_isShared_786_ = v_isSharedCheck_790_;
goto v_resetjp_784_;
}
else
{
lean_inc(v_a_783_);
lean_dec(v___x_782_);
v___x_785_ = lean_box(0);
v_isShared_786_ = v_isSharedCheck_790_;
goto v_resetjp_784_;
}
v_resetjp_784_:
{
lean_object* v___x_788_; 
if (v_isShared_786_ == 0)
{
v___x_788_ = v___x_785_;
goto v_reusejp_787_;
}
else
{
lean_object* v_reuseFailAlloc_789_; 
v_reuseFailAlloc_789_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_789_, 0, v_a_783_);
v___x_788_ = v_reuseFailAlloc_789_;
goto v_reusejp_787_;
}
v_reusejp_787_:
{
return v___x_788_;
}
}
}
else
{
lean_object* v_a_791_; lean_object* v___x_793_; uint8_t v_isShared_794_; uint8_t v_isSharedCheck_809_; 
v_a_791_ = lean_ctor_get(v___x_782_, 0);
v_isSharedCheck_809_ = !lean_is_exclusive(v___x_782_);
if (v_isSharedCheck_809_ == 0)
{
v___x_793_ = v___x_782_;
v_isShared_794_ = v_isSharedCheck_809_;
goto v_resetjp_792_;
}
else
{
lean_inc(v_a_791_);
lean_dec(v___x_782_);
v___x_793_ = lean_box(0);
v_isShared_794_ = v_isSharedCheck_809_;
goto v_resetjp_792_;
}
v_resetjp_792_:
{
lean_object* v_fst_795_; lean_object* v_snd_796_; lean_object* v___x_798_; uint8_t v_isShared_799_; uint8_t v_isSharedCheck_808_; 
v_fst_795_ = lean_ctor_get(v_a_791_, 0);
v_snd_796_ = lean_ctor_get(v_a_791_, 1);
v_isSharedCheck_808_ = !lean_is_exclusive(v_a_791_);
if (v_isSharedCheck_808_ == 0)
{
v___x_798_ = v_a_791_;
v_isShared_799_ = v_isSharedCheck_808_;
goto v_resetjp_797_;
}
else
{
lean_inc(v_snd_796_);
lean_inc(v_fst_795_);
lean_dec(v_a_791_);
v___x_798_ = lean_box(0);
v_isShared_799_ = v_isSharedCheck_808_;
goto v_resetjp_797_;
}
v_resetjp_797_:
{
lean_object* v___f_800_; lean_object* v___x_801_; lean_object* v___x_803_; 
v___f_800_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__3___boxed), 6, 4);
lean_closure_set(v___f_800_, 0, v_fst_756_);
lean_closure_set(v___f_800_, 1, v_fst_768_);
lean_closure_set(v___f_800_, 2, v_fst_780_);
lean_closure_set(v___f_800_, 3, v_fst_795_);
v___x_801_ = lp_TensorEngine_PrimCheck_flatten(v_fst_732_, v_fst_744_, v___f_800_);
if (v_isShared_799_ == 0)
{
lean_ctor_set(v___x_798_, 0, v___x_801_);
v___x_803_ = v___x_798_;
goto v_reusejp_802_;
}
else
{
lean_object* v_reuseFailAlloc_807_; 
v_reuseFailAlloc_807_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_807_, 0, v___x_801_);
lean_ctor_set(v_reuseFailAlloc_807_, 1, v_snd_796_);
v___x_803_ = v_reuseFailAlloc_807_;
goto v_reusejp_802_;
}
v_reusejp_802_:
{
lean_object* v___x_805_; 
if (v_isShared_794_ == 0)
{
lean_ctor_set(v___x_793_, 0, v___x_803_);
v___x_805_ = v___x_793_;
goto v_reusejp_804_;
}
else
{
lean_object* v_reuseFailAlloc_806_; 
v_reuseFailAlloc_806_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_806_, 0, v___x_803_);
v___x_805_ = v_reuseFailAlloc_806_;
goto v_reusejp_804_;
}
v_reusejp_804_:
{
return v___x_805_;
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
lean_object* v___x_810_; 
v___x_810_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_810_) == 0)
{
lean_object* v_a_811_; lean_object* v___x_813_; uint8_t v_isShared_814_; uint8_t v_isSharedCheck_818_; 
v_a_811_ = lean_ctor_get(v___x_810_, 0);
v_isSharedCheck_818_ = !lean_is_exclusive(v___x_810_);
if (v_isSharedCheck_818_ == 0)
{
v___x_813_ = v___x_810_;
v_isShared_814_ = v_isSharedCheck_818_;
goto v_resetjp_812_;
}
else
{
lean_inc(v_a_811_);
lean_dec(v___x_810_);
v___x_813_ = lean_box(0);
v_isShared_814_ = v_isSharedCheck_818_;
goto v_resetjp_812_;
}
v_resetjp_812_:
{
lean_object* v___x_816_; 
if (v_isShared_814_ == 0)
{
v___x_816_ = v___x_813_;
goto v_reusejp_815_;
}
else
{
lean_object* v_reuseFailAlloc_817_; 
v_reuseFailAlloc_817_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_817_, 0, v_a_811_);
v___x_816_ = v_reuseFailAlloc_817_;
goto v_reusejp_815_;
}
v_reusejp_815_:
{
return v___x_816_;
}
}
}
else
{
lean_object* v_a_819_; lean_object* v_fst_820_; lean_object* v_snd_821_; lean_object* v___x_822_; 
v_a_819_ = lean_ctor_get(v___x_810_, 0);
lean_inc(v_a_819_);
lean_dec_ref_known(v___x_810_, 1);
v_fst_820_ = lean_ctor_get(v_a_819_, 0);
lean_inc(v_fst_820_);
v_snd_821_ = lean_ctor_get(v_a_819_, 1);
lean_inc(v_snd_821_);
lean_dec(v_a_819_);
v___x_822_ = lp_TensorEngine_PrimCheck_float(v_snd_821_);
if (lean_obj_tag(v___x_822_) == 0)
{
lean_object* v_a_823_; lean_object* v___x_825_; uint8_t v_isShared_826_; uint8_t v_isSharedCheck_830_; 
lean_dec(v_fst_820_);
v_a_823_ = lean_ctor_get(v___x_822_, 0);
v_isSharedCheck_830_ = !lean_is_exclusive(v___x_822_);
if (v_isSharedCheck_830_ == 0)
{
v___x_825_ = v___x_822_;
v_isShared_826_ = v_isSharedCheck_830_;
goto v_resetjp_824_;
}
else
{
lean_inc(v_a_823_);
lean_dec(v___x_822_);
v___x_825_ = lean_box(0);
v_isShared_826_ = v_isSharedCheck_830_;
goto v_resetjp_824_;
}
v_resetjp_824_:
{
lean_object* v___x_828_; 
if (v_isShared_826_ == 0)
{
v___x_828_ = v___x_825_;
goto v_reusejp_827_;
}
else
{
lean_object* v_reuseFailAlloc_829_; 
v_reuseFailAlloc_829_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_829_, 0, v_a_823_);
v___x_828_ = v_reuseFailAlloc_829_;
goto v_reusejp_827_;
}
v_reusejp_827_:
{
return v___x_828_;
}
}
}
else
{
lean_object* v_a_831_; lean_object* v_fst_832_; lean_object* v_snd_833_; lean_object* v___x_834_; 
v_a_831_ = lean_ctor_get(v___x_822_, 0);
lean_inc(v_a_831_);
lean_dec_ref_known(v___x_822_, 1);
v_fst_832_ = lean_ctor_get(v_a_831_, 0);
lean_inc(v_fst_832_);
v_snd_833_ = lean_ctor_get(v_a_831_, 1);
lean_inc(v_snd_833_);
lean_dec(v_a_831_);
v___x_834_ = lp_TensorEngine_PrimCheck_nat(v_snd_833_);
if (lean_obj_tag(v___x_834_) == 0)
{
lean_object* v_a_835_; lean_object* v___x_837_; uint8_t v_isShared_838_; uint8_t v_isSharedCheck_842_; 
lean_dec(v_fst_832_);
lean_dec(v_fst_820_);
v_a_835_ = lean_ctor_get(v___x_834_, 0);
v_isSharedCheck_842_ = !lean_is_exclusive(v___x_834_);
if (v_isSharedCheck_842_ == 0)
{
v___x_837_ = v___x_834_;
v_isShared_838_ = v_isSharedCheck_842_;
goto v_resetjp_836_;
}
else
{
lean_inc(v_a_835_);
lean_dec(v___x_834_);
v___x_837_ = lean_box(0);
v_isShared_838_ = v_isSharedCheck_842_;
goto v_resetjp_836_;
}
v_resetjp_836_:
{
lean_object* v___x_840_; 
if (v_isShared_838_ == 0)
{
v___x_840_ = v___x_837_;
goto v_reusejp_839_;
}
else
{
lean_object* v_reuseFailAlloc_841_; 
v_reuseFailAlloc_841_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_841_, 0, v_a_835_);
v___x_840_ = v_reuseFailAlloc_841_;
goto v_reusejp_839_;
}
v_reusejp_839_:
{
return v___x_840_;
}
}
}
else
{
lean_object* v_a_843_; lean_object* v_fst_844_; lean_object* v_snd_845_; lean_object* v___x_846_; uint8_t v___x_847_; 
v_a_843_ = lean_ctor_get(v___x_834_, 0);
lean_inc(v_a_843_);
lean_dec_ref_known(v___x_834_, 1);
v_fst_844_ = lean_ctor_get(v_a_843_, 0);
lean_inc(v_fst_844_);
v_snd_845_ = lean_ctor_get(v_a_843_, 1);
lean_inc(v_snd_845_);
lean_dec(v_a_843_);
v___x_846_ = lean_unsigned_to_nat(1u);
v___x_847_ = lean_nat_dec_eq(v_fst_844_, v___x_846_);
lean_dec(v_fst_844_);
if (v___x_847_ == 0)
{
lean_object* v___x_848_; 
lean_inc(v_fst_820_);
v___x_848_ = lp_TensorEngine_PrimCheck_vector(v_fst_820_, v_snd_845_);
if (lean_obj_tag(v___x_848_) == 0)
{
lean_object* v_a_849_; lean_object* v___x_851_; uint8_t v_isShared_852_; uint8_t v_isSharedCheck_856_; 
lean_dec(v_fst_832_);
lean_dec(v_fst_820_);
v_a_849_ = lean_ctor_get(v___x_848_, 0);
v_isSharedCheck_856_ = !lean_is_exclusive(v___x_848_);
if (v_isSharedCheck_856_ == 0)
{
v___x_851_ = v___x_848_;
v_isShared_852_ = v_isSharedCheck_856_;
goto v_resetjp_850_;
}
else
{
lean_inc(v_a_849_);
lean_dec(v___x_848_);
v___x_851_ = lean_box(0);
v_isShared_852_ = v_isSharedCheck_856_;
goto v_resetjp_850_;
}
v_resetjp_850_:
{
lean_object* v___x_854_; 
if (v_isShared_852_ == 0)
{
v___x_854_ = v___x_851_;
goto v_reusejp_853_;
}
else
{
lean_object* v_reuseFailAlloc_855_; 
v_reuseFailAlloc_855_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_855_, 0, v_a_849_);
v___x_854_ = v_reuseFailAlloc_855_;
goto v_reusejp_853_;
}
v_reusejp_853_:
{
return v___x_854_;
}
}
}
else
{
lean_object* v_a_857_; lean_object* v___x_859_; uint8_t v_isShared_860_; uint8_t v_isSharedCheck_875_; 
v_a_857_ = lean_ctor_get(v___x_848_, 0);
v_isSharedCheck_875_ = !lean_is_exclusive(v___x_848_);
if (v_isSharedCheck_875_ == 0)
{
v___x_859_ = v___x_848_;
v_isShared_860_ = v_isSharedCheck_875_;
goto v_resetjp_858_;
}
else
{
lean_inc(v_a_857_);
lean_dec(v___x_848_);
v___x_859_ = lean_box(0);
v_isShared_860_ = v_isSharedCheck_875_;
goto v_resetjp_858_;
}
v_resetjp_858_:
{
lean_object* v_fst_861_; lean_object* v_snd_862_; lean_object* v___x_864_; uint8_t v_isShared_865_; uint8_t v_isSharedCheck_874_; 
v_fst_861_ = lean_ctor_get(v_a_857_, 0);
v_snd_862_ = lean_ctor_get(v_a_857_, 1);
v_isSharedCheck_874_ = !lean_is_exclusive(v_a_857_);
if (v_isSharedCheck_874_ == 0)
{
v___x_864_ = v_a_857_;
v_isShared_865_ = v_isSharedCheck_874_;
goto v_resetjp_863_;
}
else
{
lean_inc(v_snd_862_);
lean_inc(v_fst_861_);
lean_dec(v_a_857_);
v___x_864_ = lean_box(0);
v_isShared_865_ = v_isSharedCheck_874_;
goto v_resetjp_863_;
}
v_resetjp_863_:
{
lean_object* v___f_866_; lean_object* v___x_867_; lean_object* v___x_869_; 
lean_inc(v_fst_820_);
v___f_866_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__4___boxed), 4, 3);
lean_closure_set(v___f_866_, 0, v_fst_820_);
lean_closure_set(v___f_866_, 1, v_fst_832_);
lean_closure_set(v___f_866_, 2, v_fst_861_);
v___x_867_ = lp_TensorEngine_PrimCheck_values(v_fst_820_, v___f_866_);
if (v_isShared_865_ == 0)
{
lean_ctor_set(v___x_864_, 0, v___x_867_);
v___x_869_ = v___x_864_;
goto v_reusejp_868_;
}
else
{
lean_object* v_reuseFailAlloc_873_; 
v_reuseFailAlloc_873_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_873_, 0, v___x_867_);
lean_ctor_set(v_reuseFailAlloc_873_, 1, v_snd_862_);
v___x_869_ = v_reuseFailAlloc_873_;
goto v_reusejp_868_;
}
v_reusejp_868_:
{
lean_object* v___x_871_; 
if (v_isShared_860_ == 0)
{
lean_ctor_set(v___x_859_, 0, v___x_869_);
v___x_871_ = v___x_859_;
goto v_reusejp_870_;
}
else
{
lean_object* v_reuseFailAlloc_872_; 
v_reuseFailAlloc_872_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_872_, 0, v___x_869_);
v___x_871_ = v_reuseFailAlloc_872_;
goto v_reusejp_870_;
}
v_reusejp_870_:
{
return v___x_871_;
}
}
}
}
}
}
else
{
lean_object* v___x_876_; 
lean_inc(v_fst_820_);
v___x_876_ = lp_TensorEngine_PrimCheck_vector(v_fst_820_, v_snd_845_);
if (lean_obj_tag(v___x_876_) == 0)
{
lean_object* v_a_877_; lean_object* v___x_879_; uint8_t v_isShared_880_; uint8_t v_isSharedCheck_884_; 
lean_dec(v_fst_832_);
lean_dec(v_fst_820_);
v_a_877_ = lean_ctor_get(v___x_876_, 0);
v_isSharedCheck_884_ = !lean_is_exclusive(v___x_876_);
if (v_isSharedCheck_884_ == 0)
{
v___x_879_ = v___x_876_;
v_isShared_880_ = v_isSharedCheck_884_;
goto v_resetjp_878_;
}
else
{
lean_inc(v_a_877_);
lean_dec(v___x_876_);
v___x_879_ = lean_box(0);
v_isShared_880_ = v_isSharedCheck_884_;
goto v_resetjp_878_;
}
v_resetjp_878_:
{
lean_object* v___x_882_; 
if (v_isShared_880_ == 0)
{
v___x_882_ = v___x_879_;
goto v_reusejp_881_;
}
else
{
lean_object* v_reuseFailAlloc_883_; 
v_reuseFailAlloc_883_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_883_, 0, v_a_877_);
v___x_882_ = v_reuseFailAlloc_883_;
goto v_reusejp_881_;
}
v_reusejp_881_:
{
return v___x_882_;
}
}
}
else
{
lean_object* v_a_885_; lean_object* v_fst_886_; lean_object* v_snd_887_; lean_object* v___x_888_; 
v_a_885_ = lean_ctor_get(v___x_876_, 0);
lean_inc(v_a_885_);
lean_dec_ref_known(v___x_876_, 1);
v_fst_886_ = lean_ctor_get(v_a_885_, 0);
lean_inc(v_fst_886_);
v_snd_887_ = lean_ctor_get(v_a_885_, 1);
lean_inc(v_snd_887_);
lean_dec(v_a_885_);
lean_inc(v_fst_820_);
v___x_888_ = lp_TensorEngine_PrimCheck_vector(v_fst_820_, v_snd_887_);
if (lean_obj_tag(v___x_888_) == 0)
{
lean_object* v_a_889_; lean_object* v___x_891_; uint8_t v_isShared_892_; uint8_t v_isSharedCheck_896_; 
lean_dec(v_fst_886_);
lean_dec(v_fst_832_);
lean_dec(v_fst_820_);
v_a_889_ = lean_ctor_get(v___x_888_, 0);
v_isSharedCheck_896_ = !lean_is_exclusive(v___x_888_);
if (v_isSharedCheck_896_ == 0)
{
v___x_891_ = v___x_888_;
v_isShared_892_ = v_isSharedCheck_896_;
goto v_resetjp_890_;
}
else
{
lean_inc(v_a_889_);
lean_dec(v___x_888_);
v___x_891_ = lean_box(0);
v_isShared_892_ = v_isSharedCheck_896_;
goto v_resetjp_890_;
}
v_resetjp_890_:
{
lean_object* v___x_894_; 
if (v_isShared_892_ == 0)
{
v___x_894_ = v___x_891_;
goto v_reusejp_893_;
}
else
{
lean_object* v_reuseFailAlloc_895_; 
v_reuseFailAlloc_895_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_895_, 0, v_a_889_);
v___x_894_ = v_reuseFailAlloc_895_;
goto v_reusejp_893_;
}
v_reusejp_893_:
{
return v___x_894_;
}
}
}
else
{
lean_object* v_a_897_; lean_object* v___x_899_; uint8_t v_isShared_900_; uint8_t v_isSharedCheck_915_; 
v_a_897_ = lean_ctor_get(v___x_888_, 0);
v_isSharedCheck_915_ = !lean_is_exclusive(v___x_888_);
if (v_isSharedCheck_915_ == 0)
{
v___x_899_ = v___x_888_;
v_isShared_900_ = v_isSharedCheck_915_;
goto v_resetjp_898_;
}
else
{
lean_inc(v_a_897_);
lean_dec(v___x_888_);
v___x_899_ = lean_box(0);
v_isShared_900_ = v_isSharedCheck_915_;
goto v_resetjp_898_;
}
v_resetjp_898_:
{
lean_object* v_fst_901_; lean_object* v_snd_902_; lean_object* v___x_904_; uint8_t v_isShared_905_; uint8_t v_isSharedCheck_914_; 
v_fst_901_ = lean_ctor_get(v_a_897_, 0);
v_snd_902_ = lean_ctor_get(v_a_897_, 1);
v_isSharedCheck_914_ = !lean_is_exclusive(v_a_897_);
if (v_isSharedCheck_914_ == 0)
{
v___x_904_ = v_a_897_;
v_isShared_905_ = v_isSharedCheck_914_;
goto v_resetjp_903_;
}
else
{
lean_inc(v_snd_902_);
lean_inc(v_fst_901_);
lean_dec(v_a_897_);
v___x_904_ = lean_box(0);
v_isShared_905_ = v_isSharedCheck_914_;
goto v_resetjp_903_;
}
v_resetjp_903_:
{
lean_object* v___f_906_; lean_object* v___x_907_; lean_object* v___x_909_; 
lean_inc(v_fst_820_);
v___f_906_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__5___boxed), 5, 4);
lean_closure_set(v___f_906_, 0, v_fst_820_);
lean_closure_set(v___f_906_, 1, v_fst_832_);
lean_closure_set(v___f_906_, 2, v_fst_886_);
lean_closure_set(v___f_906_, 3, v_fst_901_);
v___x_907_ = lp_TensorEngine_PrimCheck_values(v_fst_820_, v___f_906_);
if (v_isShared_905_ == 0)
{
lean_ctor_set(v___x_904_, 0, v___x_907_);
v___x_909_ = v___x_904_;
goto v_reusejp_908_;
}
else
{
lean_object* v_reuseFailAlloc_913_; 
v_reuseFailAlloc_913_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_913_, 0, v___x_907_);
lean_ctor_set(v_reuseFailAlloc_913_, 1, v_snd_902_);
v___x_909_ = v_reuseFailAlloc_913_;
goto v_reusejp_908_;
}
v_reusejp_908_:
{
lean_object* v___x_911_; 
if (v_isShared_900_ == 0)
{
lean_ctor_set(v___x_899_, 0, v___x_909_);
v___x_911_ = v___x_899_;
goto v_reusejp_910_;
}
else
{
lean_object* v_reuseFailAlloc_912_; 
v_reuseFailAlloc_912_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_912_, 0, v___x_909_);
v___x_911_ = v_reuseFailAlloc_912_;
goto v_reusejp_910_;
}
v_reusejp_910_:
{
return v___x_911_;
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
lean_object* v___x_916_; 
v___x_916_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_916_) == 0)
{
lean_object* v_a_917_; lean_object* v___x_919_; uint8_t v_isShared_920_; uint8_t v_isSharedCheck_924_; 
v_a_917_ = lean_ctor_get(v___x_916_, 0);
v_isSharedCheck_924_ = !lean_is_exclusive(v___x_916_);
if (v_isSharedCheck_924_ == 0)
{
v___x_919_ = v___x_916_;
v_isShared_920_ = v_isSharedCheck_924_;
goto v_resetjp_918_;
}
else
{
lean_inc(v_a_917_);
lean_dec(v___x_916_);
v___x_919_ = lean_box(0);
v_isShared_920_ = v_isSharedCheck_924_;
goto v_resetjp_918_;
}
v_resetjp_918_:
{
lean_object* v___x_922_; 
if (v_isShared_920_ == 0)
{
v___x_922_ = v___x_919_;
goto v_reusejp_921_;
}
else
{
lean_object* v_reuseFailAlloc_923_; 
v_reuseFailAlloc_923_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_923_, 0, v_a_917_);
v___x_922_ = v_reuseFailAlloc_923_;
goto v_reusejp_921_;
}
v_reusejp_921_:
{
return v___x_922_;
}
}
}
else
{
lean_object* v_a_925_; lean_object* v_fst_926_; lean_object* v_snd_927_; lean_object* v___x_928_; 
v_a_925_ = lean_ctor_get(v___x_916_, 0);
lean_inc(v_a_925_);
lean_dec_ref_known(v___x_916_, 1);
v_fst_926_ = lean_ctor_get(v_a_925_, 0);
lean_inc(v_fst_926_);
v_snd_927_ = lean_ctor_get(v_a_925_, 1);
lean_inc(v_snd_927_);
lean_dec(v_a_925_);
v___x_928_ = lp_TensorEngine_PrimCheck_nat(v_snd_927_);
if (lean_obj_tag(v___x_928_) == 0)
{
lean_object* v_a_929_; lean_object* v___x_931_; uint8_t v_isShared_932_; uint8_t v_isSharedCheck_936_; 
lean_dec(v_fst_926_);
v_a_929_ = lean_ctor_get(v___x_928_, 0);
v_isSharedCheck_936_ = !lean_is_exclusive(v___x_928_);
if (v_isSharedCheck_936_ == 0)
{
v___x_931_ = v___x_928_;
v_isShared_932_ = v_isSharedCheck_936_;
goto v_resetjp_930_;
}
else
{
lean_inc(v_a_929_);
lean_dec(v___x_928_);
v___x_931_ = lean_box(0);
v_isShared_932_ = v_isSharedCheck_936_;
goto v_resetjp_930_;
}
v_resetjp_930_:
{
lean_object* v___x_934_; 
if (v_isShared_932_ == 0)
{
v___x_934_ = v___x_931_;
goto v_reusejp_933_;
}
else
{
lean_object* v_reuseFailAlloc_935_; 
v_reuseFailAlloc_935_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_935_, 0, v_a_929_);
v___x_934_ = v_reuseFailAlloc_935_;
goto v_reusejp_933_;
}
v_reusejp_933_:
{
return v___x_934_;
}
}
}
else
{
lean_object* v_a_937_; lean_object* v_fst_938_; lean_object* v_snd_939_; lean_object* v___x_940_; 
v_a_937_ = lean_ctor_get(v___x_928_, 0);
lean_inc(v_a_937_);
lean_dec_ref_known(v___x_928_, 1);
v_fst_938_ = lean_ctor_get(v_a_937_, 0);
lean_inc(v_fst_938_);
v_snd_939_ = lean_ctor_get(v_a_937_, 1);
lean_inc(v_snd_939_);
lean_dec(v_a_937_);
v___x_940_ = lp_TensorEngine_PrimCheck_float(v_snd_939_);
if (lean_obj_tag(v___x_940_) == 0)
{
lean_object* v_a_941_; lean_object* v___x_943_; uint8_t v_isShared_944_; uint8_t v_isSharedCheck_948_; 
lean_dec(v_fst_938_);
lean_dec(v_fst_926_);
v_a_941_ = lean_ctor_get(v___x_940_, 0);
v_isSharedCheck_948_ = !lean_is_exclusive(v___x_940_);
if (v_isSharedCheck_948_ == 0)
{
v___x_943_ = v___x_940_;
v_isShared_944_ = v_isSharedCheck_948_;
goto v_resetjp_942_;
}
else
{
lean_inc(v_a_941_);
lean_dec(v___x_940_);
v___x_943_ = lean_box(0);
v_isShared_944_ = v_isSharedCheck_948_;
goto v_resetjp_942_;
}
v_resetjp_942_:
{
lean_object* v___x_946_; 
if (v_isShared_944_ == 0)
{
v___x_946_ = v___x_943_;
goto v_reusejp_945_;
}
else
{
lean_object* v_reuseFailAlloc_947_; 
v_reuseFailAlloc_947_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_947_, 0, v_a_941_);
v___x_946_ = v_reuseFailAlloc_947_;
goto v_reusejp_945_;
}
v_reusejp_945_:
{
return v___x_946_;
}
}
}
else
{
lean_object* v_a_949_; lean_object* v_fst_950_; lean_object* v_snd_951_; lean_object* v___x_952_; 
v_a_949_ = lean_ctor_get(v___x_940_, 0);
lean_inc(v_a_949_);
lean_dec_ref_known(v___x_940_, 1);
v_fst_950_ = lean_ctor_get(v_a_949_, 0);
lean_inc(v_fst_950_);
v_snd_951_ = lean_ctor_get(v_a_949_, 1);
lean_inc(v_snd_951_);
lean_dec(v_a_949_);
lean_inc(v_fst_938_);
v___x_952_ = lp_TensorEngine_PrimCheck_matrix(v_fst_926_, v_fst_938_, v_snd_951_);
if (lean_obj_tag(v___x_952_) == 0)
{
lean_object* v_a_953_; lean_object* v___x_955_; uint8_t v_isShared_956_; uint8_t v_isSharedCheck_960_; 
lean_dec(v_fst_950_);
lean_dec(v_fst_938_);
lean_dec(v_fst_926_);
v_a_953_ = lean_ctor_get(v___x_952_, 0);
v_isSharedCheck_960_ = !lean_is_exclusive(v___x_952_);
if (v_isSharedCheck_960_ == 0)
{
v___x_955_ = v___x_952_;
v_isShared_956_ = v_isSharedCheck_960_;
goto v_resetjp_954_;
}
else
{
lean_inc(v_a_953_);
lean_dec(v___x_952_);
v___x_955_ = lean_box(0);
v_isShared_956_ = v_isSharedCheck_960_;
goto v_resetjp_954_;
}
v_resetjp_954_:
{
lean_object* v___x_958_; 
if (v_isShared_956_ == 0)
{
v___x_958_ = v___x_955_;
goto v_reusejp_957_;
}
else
{
lean_object* v_reuseFailAlloc_959_; 
v_reuseFailAlloc_959_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_959_, 0, v_a_953_);
v___x_958_ = v_reuseFailAlloc_959_;
goto v_reusejp_957_;
}
v_reusejp_957_:
{
return v___x_958_;
}
}
}
else
{
lean_object* v_a_961_; lean_object* v_fst_962_; lean_object* v_snd_963_; lean_object* v___x_964_; 
v_a_961_ = lean_ctor_get(v___x_952_, 0);
lean_inc(v_a_961_);
lean_dec_ref_known(v___x_952_, 1);
v_fst_962_ = lean_ctor_get(v_a_961_, 0);
lean_inc(v_fst_962_);
v_snd_963_ = lean_ctor_get(v_a_961_, 1);
lean_inc(v_snd_963_);
lean_dec(v_a_961_);
lean_inc(v_fst_926_);
v___x_964_ = lp_TensorEngine_PrimCheck_vector(v_fst_926_, v_snd_963_);
if (lean_obj_tag(v___x_964_) == 0)
{
lean_object* v_a_965_; lean_object* v___x_967_; uint8_t v_isShared_968_; uint8_t v_isSharedCheck_972_; 
lean_dec(v_fst_962_);
lean_dec(v_fst_950_);
lean_dec(v_fst_938_);
lean_dec(v_fst_926_);
v_a_965_ = lean_ctor_get(v___x_964_, 0);
v_isSharedCheck_972_ = !lean_is_exclusive(v___x_964_);
if (v_isSharedCheck_972_ == 0)
{
v___x_967_ = v___x_964_;
v_isShared_968_ = v_isSharedCheck_972_;
goto v_resetjp_966_;
}
else
{
lean_inc(v_a_965_);
lean_dec(v___x_964_);
v___x_967_ = lean_box(0);
v_isShared_968_ = v_isSharedCheck_972_;
goto v_resetjp_966_;
}
v_resetjp_966_:
{
lean_object* v___x_970_; 
if (v_isShared_968_ == 0)
{
v___x_970_ = v___x_967_;
goto v_reusejp_969_;
}
else
{
lean_object* v_reuseFailAlloc_971_; 
v_reuseFailAlloc_971_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_971_, 0, v_a_965_);
v___x_970_ = v_reuseFailAlloc_971_;
goto v_reusejp_969_;
}
v_reusejp_969_:
{
return v___x_970_;
}
}
}
else
{
lean_object* v_a_973_; lean_object* v___x_975_; uint8_t v_isShared_976_; uint8_t v_isSharedCheck_991_; 
v_a_973_ = lean_ctor_get(v___x_964_, 0);
v_isSharedCheck_991_ = !lean_is_exclusive(v___x_964_);
if (v_isSharedCheck_991_ == 0)
{
v___x_975_ = v___x_964_;
v_isShared_976_ = v_isSharedCheck_991_;
goto v_resetjp_974_;
}
else
{
lean_inc(v_a_973_);
lean_dec(v___x_964_);
v___x_975_ = lean_box(0);
v_isShared_976_ = v_isSharedCheck_991_;
goto v_resetjp_974_;
}
v_resetjp_974_:
{
lean_object* v_fst_977_; lean_object* v_snd_978_; lean_object* v___x_980_; uint8_t v_isShared_981_; uint8_t v_isSharedCheck_990_; 
v_fst_977_ = lean_ctor_get(v_a_973_, 0);
v_snd_978_ = lean_ctor_get(v_a_973_, 1);
v_isSharedCheck_990_ = !lean_is_exclusive(v_a_973_);
if (v_isSharedCheck_990_ == 0)
{
v___x_980_ = v_a_973_;
v_isShared_981_ = v_isSharedCheck_990_;
goto v_resetjp_979_;
}
else
{
lean_inc(v_snd_978_);
lean_inc(v_fst_977_);
lean_dec(v_a_973_);
v___x_980_ = lean_box(0);
v_isShared_981_ = v_isSharedCheck_990_;
goto v_resetjp_979_;
}
v_resetjp_979_:
{
lean_object* v___f_982_; lean_object* v___x_983_; lean_object* v___x_985_; 
v___f_982_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__6___boxed), 5, 4);
lean_closure_set(v___f_982_, 0, v_fst_926_);
lean_closure_set(v___f_982_, 1, v_fst_950_);
lean_closure_set(v___f_982_, 2, v_fst_962_);
lean_closure_set(v___f_982_, 3, v_fst_977_);
v___x_983_ = lp_TensorEngine_PrimCheck_values(v_fst_938_, v___f_982_);
if (v_isShared_981_ == 0)
{
lean_ctor_set(v___x_980_, 0, v___x_983_);
v___x_985_ = v___x_980_;
goto v_reusejp_984_;
}
else
{
lean_object* v_reuseFailAlloc_989_; 
v_reuseFailAlloc_989_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_989_, 0, v___x_983_);
lean_ctor_set(v_reuseFailAlloc_989_, 1, v_snd_978_);
v___x_985_ = v_reuseFailAlloc_989_;
goto v_reusejp_984_;
}
v_reusejp_984_:
{
lean_object* v___x_987_; 
if (v_isShared_976_ == 0)
{
lean_ctor_set(v___x_975_, 0, v___x_985_);
v___x_987_ = v___x_975_;
goto v_reusejp_986_;
}
else
{
lean_object* v_reuseFailAlloc_988_; 
v_reuseFailAlloc_988_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_988_, 0, v___x_985_);
v___x_987_ = v_reuseFailAlloc_988_;
goto v_reusejp_986_;
}
v_reusejp_986_:
{
return v___x_987_;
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
lean_object* v___x_992_; 
v___x_992_ = lp_TensorEngine_PrimCheck_nat(v_a_521_);
if (lean_obj_tag(v___x_992_) == 0)
{
lean_object* v_a_993_; lean_object* v___x_995_; uint8_t v_isShared_996_; uint8_t v_isSharedCheck_1000_; 
v_a_993_ = lean_ctor_get(v___x_992_, 0);
v_isSharedCheck_1000_ = !lean_is_exclusive(v___x_992_);
if (v_isSharedCheck_1000_ == 0)
{
v___x_995_ = v___x_992_;
v_isShared_996_ = v_isSharedCheck_1000_;
goto v_resetjp_994_;
}
else
{
lean_inc(v_a_993_);
lean_dec(v___x_992_);
v___x_995_ = lean_box(0);
v_isShared_996_ = v_isSharedCheck_1000_;
goto v_resetjp_994_;
}
v_resetjp_994_:
{
lean_object* v___x_998_; 
if (v_isShared_996_ == 0)
{
v___x_998_ = v___x_995_;
goto v_reusejp_997_;
}
else
{
lean_object* v_reuseFailAlloc_999_; 
v_reuseFailAlloc_999_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_999_, 0, v_a_993_);
v___x_998_ = v_reuseFailAlloc_999_;
goto v_reusejp_997_;
}
v_reusejp_997_:
{
return v___x_998_;
}
}
}
else
{
lean_object* v_a_1001_; lean_object* v_fst_1002_; lean_object* v_snd_1003_; lean_object* v___x_1004_; 
v_a_1001_ = lean_ctor_get(v___x_992_, 0);
lean_inc(v_a_1001_);
lean_dec_ref_known(v___x_992_, 1);
v_fst_1002_ = lean_ctor_get(v_a_1001_, 0);
lean_inc(v_fst_1002_);
v_snd_1003_ = lean_ctor_get(v_a_1001_, 1);
lean_inc(v_snd_1003_);
lean_dec(v_a_1001_);
v___x_1004_ = lp_TensorEngine_PrimCheck_nat(v_snd_1003_);
if (lean_obj_tag(v___x_1004_) == 0)
{
lean_object* v_a_1005_; lean_object* v___x_1007_; uint8_t v_isShared_1008_; uint8_t v_isSharedCheck_1012_; 
lean_dec(v_fst_1002_);
v_a_1005_ = lean_ctor_get(v___x_1004_, 0);
v_isSharedCheck_1012_ = !lean_is_exclusive(v___x_1004_);
if (v_isSharedCheck_1012_ == 0)
{
v___x_1007_ = v___x_1004_;
v_isShared_1008_ = v_isSharedCheck_1012_;
goto v_resetjp_1006_;
}
else
{
lean_inc(v_a_1005_);
lean_dec(v___x_1004_);
v___x_1007_ = lean_box(0);
v_isShared_1008_ = v_isSharedCheck_1012_;
goto v_resetjp_1006_;
}
v_resetjp_1006_:
{
lean_object* v___x_1010_; 
if (v_isShared_1008_ == 0)
{
v___x_1010_ = v___x_1007_;
goto v_reusejp_1009_;
}
else
{
lean_object* v_reuseFailAlloc_1011_; 
v_reuseFailAlloc_1011_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1011_, 0, v_a_1005_);
v___x_1010_ = v_reuseFailAlloc_1011_;
goto v_reusejp_1009_;
}
v_reusejp_1009_:
{
return v___x_1010_;
}
}
}
else
{
lean_object* v_a_1013_; lean_object* v_fst_1014_; lean_object* v_snd_1015_; lean_object* v___x_1016_; 
v_a_1013_ = lean_ctor_get(v___x_1004_, 0);
lean_inc(v_a_1013_);
lean_dec_ref_known(v___x_1004_, 1);
v_fst_1014_ = lean_ctor_get(v_a_1013_, 0);
lean_inc(v_fst_1014_);
v_snd_1015_ = lean_ctor_get(v_a_1013_, 1);
lean_inc(v_snd_1015_);
lean_dec(v_a_1013_);
v___x_1016_ = lp_TensorEngine_PrimCheck_float(v_snd_1015_);
if (lean_obj_tag(v___x_1016_) == 0)
{
lean_object* v_a_1017_; lean_object* v___x_1019_; uint8_t v_isShared_1020_; uint8_t v_isSharedCheck_1024_; 
lean_dec(v_fst_1014_);
lean_dec(v_fst_1002_);
v_a_1017_ = lean_ctor_get(v___x_1016_, 0);
v_isSharedCheck_1024_ = !lean_is_exclusive(v___x_1016_);
if (v_isSharedCheck_1024_ == 0)
{
v___x_1019_ = v___x_1016_;
v_isShared_1020_ = v_isSharedCheck_1024_;
goto v_resetjp_1018_;
}
else
{
lean_inc(v_a_1017_);
lean_dec(v___x_1016_);
v___x_1019_ = lean_box(0);
v_isShared_1020_ = v_isSharedCheck_1024_;
goto v_resetjp_1018_;
}
v_resetjp_1018_:
{
lean_object* v___x_1022_; 
if (v_isShared_1020_ == 0)
{
v___x_1022_ = v___x_1019_;
goto v_reusejp_1021_;
}
else
{
lean_object* v_reuseFailAlloc_1023_; 
v_reuseFailAlloc_1023_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1023_, 0, v_a_1017_);
v___x_1022_ = v_reuseFailAlloc_1023_;
goto v_reusejp_1021_;
}
v_reusejp_1021_:
{
return v___x_1022_;
}
}
}
else
{
lean_object* v_a_1025_; lean_object* v_fst_1026_; lean_object* v_snd_1027_; lean_object* v___x_1028_; 
v_a_1025_ = lean_ctor_get(v___x_1016_, 0);
lean_inc(v_a_1025_);
lean_dec_ref_known(v___x_1016_, 1);
v_fst_1026_ = lean_ctor_get(v_a_1025_, 0);
lean_inc(v_fst_1026_);
v_snd_1027_ = lean_ctor_get(v_a_1025_, 1);
lean_inc(v_snd_1027_);
lean_dec(v_a_1025_);
lean_inc(v_fst_1014_);
v___x_1028_ = lp_TensorEngine_PrimCheck_matrix(v_fst_1002_, v_fst_1014_, v_snd_1027_);
if (lean_obj_tag(v___x_1028_) == 0)
{
lean_object* v_a_1029_; lean_object* v___x_1031_; uint8_t v_isShared_1032_; uint8_t v_isSharedCheck_1036_; 
lean_dec(v_fst_1026_);
lean_dec(v_fst_1014_);
lean_dec(v_fst_1002_);
v_a_1029_ = lean_ctor_get(v___x_1028_, 0);
v_isSharedCheck_1036_ = !lean_is_exclusive(v___x_1028_);
if (v_isSharedCheck_1036_ == 0)
{
v___x_1031_ = v___x_1028_;
v_isShared_1032_ = v_isSharedCheck_1036_;
goto v_resetjp_1030_;
}
else
{
lean_inc(v_a_1029_);
lean_dec(v___x_1028_);
v___x_1031_ = lean_box(0);
v_isShared_1032_ = v_isSharedCheck_1036_;
goto v_resetjp_1030_;
}
v_resetjp_1030_:
{
lean_object* v___x_1034_; 
if (v_isShared_1032_ == 0)
{
v___x_1034_ = v___x_1031_;
goto v_reusejp_1033_;
}
else
{
lean_object* v_reuseFailAlloc_1035_; 
v_reuseFailAlloc_1035_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1035_, 0, v_a_1029_);
v___x_1034_ = v_reuseFailAlloc_1035_;
goto v_reusejp_1033_;
}
v_reusejp_1033_:
{
return v___x_1034_;
}
}
}
else
{
lean_object* v_a_1037_; lean_object* v_fst_1038_; lean_object* v_snd_1039_; lean_object* v___x_1040_; 
v_a_1037_ = lean_ctor_get(v___x_1028_, 0);
lean_inc(v_a_1037_);
lean_dec_ref_known(v___x_1028_, 1);
v_fst_1038_ = lean_ctor_get(v_a_1037_, 0);
lean_inc(v_fst_1038_);
v_snd_1039_ = lean_ctor_get(v_a_1037_, 1);
lean_inc(v_snd_1039_);
lean_dec(v_a_1037_);
lean_inc(v_fst_1014_);
v___x_1040_ = lp_TensorEngine_PrimCheck_vector(v_fst_1014_, v_snd_1039_);
if (lean_obj_tag(v___x_1040_) == 0)
{
lean_object* v_a_1041_; lean_object* v___x_1043_; uint8_t v_isShared_1044_; uint8_t v_isSharedCheck_1048_; 
lean_dec(v_fst_1038_);
lean_dec(v_fst_1026_);
lean_dec(v_fst_1014_);
lean_dec(v_fst_1002_);
v_a_1041_ = lean_ctor_get(v___x_1040_, 0);
v_isSharedCheck_1048_ = !lean_is_exclusive(v___x_1040_);
if (v_isSharedCheck_1048_ == 0)
{
v___x_1043_ = v___x_1040_;
v_isShared_1044_ = v_isSharedCheck_1048_;
goto v_resetjp_1042_;
}
else
{
lean_inc(v_a_1041_);
lean_dec(v___x_1040_);
v___x_1043_ = lean_box(0);
v_isShared_1044_ = v_isSharedCheck_1048_;
goto v_resetjp_1042_;
}
v_resetjp_1042_:
{
lean_object* v___x_1046_; 
if (v_isShared_1044_ == 0)
{
v___x_1046_ = v___x_1043_;
goto v_reusejp_1045_;
}
else
{
lean_object* v_reuseFailAlloc_1047_; 
v_reuseFailAlloc_1047_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1047_, 0, v_a_1041_);
v___x_1046_ = v_reuseFailAlloc_1047_;
goto v_reusejp_1045_;
}
v_reusejp_1045_:
{
return v___x_1046_;
}
}
}
else
{
lean_object* v_a_1049_; lean_object* v___x_1051_; uint8_t v_isShared_1052_; uint8_t v_isSharedCheck_1067_; 
v_a_1049_ = lean_ctor_get(v___x_1040_, 0);
v_isSharedCheck_1067_ = !lean_is_exclusive(v___x_1040_);
if (v_isSharedCheck_1067_ == 0)
{
v___x_1051_ = v___x_1040_;
v_isShared_1052_ = v_isSharedCheck_1067_;
goto v_resetjp_1050_;
}
else
{
lean_inc(v_a_1049_);
lean_dec(v___x_1040_);
v___x_1051_ = lean_box(0);
v_isShared_1052_ = v_isSharedCheck_1067_;
goto v_resetjp_1050_;
}
v_resetjp_1050_:
{
lean_object* v_fst_1053_; lean_object* v_snd_1054_; lean_object* v___x_1056_; uint8_t v_isShared_1057_; uint8_t v_isSharedCheck_1066_; 
v_fst_1053_ = lean_ctor_get(v_a_1049_, 0);
v_snd_1054_ = lean_ctor_get(v_a_1049_, 1);
v_isSharedCheck_1066_ = !lean_is_exclusive(v_a_1049_);
if (v_isSharedCheck_1066_ == 0)
{
v___x_1056_ = v_a_1049_;
v_isShared_1057_ = v_isSharedCheck_1066_;
goto v_resetjp_1055_;
}
else
{
lean_inc(v_snd_1054_);
lean_inc(v_fst_1053_);
lean_dec(v_a_1049_);
v___x_1056_ = lean_box(0);
v_isShared_1057_ = v_isSharedCheck_1066_;
goto v_resetjp_1055_;
}
v_resetjp_1055_:
{
lean_object* v___f_1058_; lean_object* v___x_1059_; lean_object* v___x_1061_; 
v___f_1058_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__7___boxed), 5, 4);
lean_closure_set(v___f_1058_, 0, v_fst_1014_);
lean_closure_set(v___f_1058_, 1, v_fst_1026_);
lean_closure_set(v___f_1058_, 2, v_fst_1038_);
lean_closure_set(v___f_1058_, 3, v_fst_1053_);
v___x_1059_ = lp_TensorEngine_PrimCheck_values(v_fst_1002_, v___f_1058_);
if (v_isShared_1057_ == 0)
{
lean_ctor_set(v___x_1056_, 0, v___x_1059_);
v___x_1061_ = v___x_1056_;
goto v_reusejp_1060_;
}
else
{
lean_object* v_reuseFailAlloc_1065_; 
v_reuseFailAlloc_1065_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1065_, 0, v___x_1059_);
lean_ctor_set(v_reuseFailAlloc_1065_, 1, v_snd_1054_);
v___x_1061_ = v_reuseFailAlloc_1065_;
goto v_reusejp_1060_;
}
v_reusejp_1060_:
{
lean_object* v___x_1063_; 
if (v_isShared_1052_ == 0)
{
lean_ctor_set(v___x_1051_, 0, v___x_1061_);
v___x_1063_ = v___x_1051_;
goto v_reusejp_1062_;
}
else
{
lean_object* v_reuseFailAlloc_1064_; 
v_reuseFailAlloc_1064_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1064_, 0, v___x_1061_);
v___x_1063_ = v_reuseFailAlloc_1064_;
goto v_reusejp_1062_;
}
v_reusejp_1062_:
{
return v___x_1063_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_1068_, lean_object* v_a_1069_){
_start:
{
lean_object* v_res_1070_; 
v_res_1070_ = lp_TensorEngine_run(v_x_1068_, v_a_1069_);
lean_dec_ref(v_x_1068_);
return v_res_1070_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1(lean_object* v_Tq_1071_, lean_object* v_Tk_1072_, lean_object* v_d_1073_, lean_object* v_p_1074_, lean_object* v_v_1075_, lean_object* v_q_1076_, lean_object* v_c_1077_){
_start:
{
double v___x_1078_; 
v___x_1078_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___redArg(v_Tk_1072_, v_p_1074_, v_v_1075_, v_q_1076_, v_c_1077_);
return v___x_1078_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1___boxed(lean_object* v_Tq_1079_, lean_object* v_Tk_1080_, lean_object* v_d_1081_, lean_object* v_p_1082_, lean_object* v_v_1083_, lean_object* v_q_1084_, lean_object* v_c_1085_){
_start:
{
double v_res_1086_; lean_object* v_r_1087_; 
v_res_1086_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00run_spec__1(v_Tq_1079_, v_Tk_1080_, v_d_1081_, v_p_1082_, v_v_1083_, v_q_1084_, v_c_1085_);
lean_dec(v_d_1081_);
lean_dec(v_Tq_1079_);
v_r_1087_ = lean_box_float(v_res_1086_);
return v_r_1087_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3(lean_object* v_Tq_1088_, lean_object* v_Tk_1089_, lean_object* v_d_1090_, double v_factor_1091_, lean_object* v_a_1092_, lean_object* v_b_1093_, lean_object* v_q_1094_, lean_object* v_k_1095_){
_start:
{
double v___x_1096_; 
v___x_1096_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___redArg(v_d_1090_, v_factor_1091_, v_a_1092_, v_b_1093_, v_q_1094_, v_k_1095_);
return v___x_1096_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3___boxed(lean_object* v_Tq_1097_, lean_object* v_Tk_1098_, lean_object* v_d_1099_, lean_object* v_factor_1100_, lean_object* v_a_1101_, lean_object* v_b_1102_, lean_object* v_q_1103_, lean_object* v_k_1104_){
_start:
{
double v_factor_boxed_1105_; double v_res_1106_; lean_object* v_r_1107_; 
v_factor_boxed_1105_ = lean_unbox_float(v_factor_1100_);
lean_dec_ref(v_factor_1100_);
v_res_1106_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00run_spec__3(v_Tq_1097_, v_Tk_1098_, v_d_1099_, v_factor_boxed_1105_, v_a_1101_, v_b_1102_, v_q_1103_, v_k_1104_);
lean_dec(v_Tk_1098_);
lean_dec(v_Tq_1097_);
v_r_1107_ = lean_box_float(v_res_1106_);
return v_r_1107_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6(lean_object* v_m_1108_, lean_object* v_n_1109_, double v_factor_1110_, lean_object* v_w_1111_, lean_object* v_x_1112_, lean_object* v_j_1113_){
_start:
{
double v___x_1114_; 
v___x_1114_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___redArg(v_m_1108_, v_factor_1110_, v_w_1111_, v_x_1112_, v_j_1113_);
return v___x_1114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6___boxed(lean_object* v_m_1115_, lean_object* v_n_1116_, lean_object* v_factor_1117_, lean_object* v_w_1118_, lean_object* v_x_1119_, lean_object* v_j_1120_){
_start:
{
double v_factor_boxed_1121_; double v_res_1122_; lean_object* v_r_1123_; 
v_factor_boxed_1121_ = lean_unbox_float(v_factor_1117_);
lean_dec_ref(v_factor_1117_);
v_res_1122_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00run_spec__6(v_m_1115_, v_n_1116_, v_factor_boxed_1121_, v_w_1118_, v_x_1119_, v_j_1120_);
lean_dec(v_n_1116_);
v_r_1123_ = lean_box_float(v_res_1122_);
return v_r_1123_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7(lean_object* v_m_1124_, lean_object* v_n_1125_, double v_factor_1126_, lean_object* v_w_1127_, lean_object* v_x_1128_, lean_object* v_i_1129_){
_start:
{
double v___x_1130_; 
v___x_1130_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___redArg(v_n_1125_, v_factor_1126_, v_w_1127_, v_x_1128_, v_i_1129_);
return v___x_1130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7___boxed(lean_object* v_m_1131_, lean_object* v_n_1132_, lean_object* v_factor_1133_, lean_object* v_w_1134_, lean_object* v_x_1135_, lean_object* v_i_1136_){
_start:
{
double v_factor_boxed_1137_; double v_res_1138_; lean_object* v_r_1139_; 
v_factor_boxed_1137_ = lean_unbox_float(v_factor_1133_);
lean_dec_ref(v_factor_1133_);
v_res_1138_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00run_spec__7(v_m_1131_, v_n_1132_, v_factor_boxed_1137_, v_w_1134_, v_x_1135_, v_i_1136_);
lean_dec(v_m_1131_);
v_r_1139_ = lean_box_float(v_res_1138_);
return v_r_1139_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17(lean_object* v_T_1140_, lean_object* v_q_1141_, lean_object* v_s_1142_, double v_x_1143_, lean_object* v_x_1144_){
_start:
{
double v___x_1145_; 
v___x_1145_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___redArg(v_q_1141_, v_s_1142_, v_x_1143_, v_x_1144_);
return v___x_1145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17___boxed(lean_object* v_T_1146_, lean_object* v_q_1147_, lean_object* v_s_1148_, lean_object* v_x_1149_, lean_object* v_x_1150_){
_start:
{
double v_x_8949__boxed_1151_; double v_res_1152_; lean_object* v_r_1153_; 
v_x_8949__boxed_1151_ = lean_unbox_float(v_x_1149_);
lean_dec_ref(v_x_1149_);
v_res_1152_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00run_spec__2_spec__4_spec__7_spec__14_spec__17(v_T_1146_, v_q_1147_, v_s_1148_, v_x_8949__boxed_1151_, v_x_1150_);
lean_dec(v_q_1147_);
lean_dec(v_T_1146_);
v_r_1153_ = lean_box_float(v_res_1152_);
return v_r_1153_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_1156_; lean_object* v___x_1157_; 
v___x_1156_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_1157_ = lp_TensorEngine_PrimCheck_mainWith(v___x_1156_);
return v___x_1157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_1158_){
_start:
{
lean_object* v_res_1159_; 
v_res_1159_ = _lean_main();
return v_res_1159_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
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
  res = initialize_TensorEngine_PrimCheck(1 /* builtin */);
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
