// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.NetFloat
// Imports: public import Init public meta import Init public import TensorEngine.Ops.Attention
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
lean_object* lp_TensorEngine_TensorEngine_Ops_linear___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_contract___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
double sqrt(double);
double lean_float_div(double, double);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_float_decLe(double, double);
double lean_float_sub(double, double);
double exp(double);
lean_object* l_Array_range(lean_object*);
size_t lean_array_size(lean_object*);
uint8_t lean_usize_dec_lt(size_t, size_t);
lean_object* lean_array_uget(lean_object*, size_t);
lean_object* lean_array_uset(lean_object*, size_t, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_array_get_borrowed(lean_object*, lean_object*, lean_object*);
lean_object* lean_string_utf8_byte_size(lean_object*);
lean_object* l_String_Slice_toNat_x21(lean_object*);
uint64_t lean_uint64_of_nat(lean_object*);
double lean_float_of_bits(uint64_t);
size_t lean_usize_add(size_t, size_t);
lean_object* lean_array_get(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
extern double l_instInhabitedFloat;
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
uint64_t lean_float_to_bits(double);
lean_object* lean_uint64_to_nat(uint64_t);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* l_String_intercalate(lean_object*, lean_object*);
lean_object* lean_array_mk(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_array_uget_borrowed(lean_object*, size_t);
lean_object* lean_string_push(lean_object*, uint32_t);
lean_object* lean_get_stdout();
lean_object* lean_get_stdin();
lean_object* l_String_Slice_trimAscii(lean_object*);
lean_object* l_String_Slice_toString(lean_object*);
lean_object* l_String_splitOnAux(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(double);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1(double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1(double, lean_object*, lean_object*, double);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg(lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1(double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0 = (const lean_object*)&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = " "};
static const lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1 = (const lean_object*)&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42(lean_object*, lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47(lean_object*, lean_object*, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1(lean_object*, lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_main___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_main___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_IO_println___at___00main_spec__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_IO_println___at___00main_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00main_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(lean_object* v_inst_1_, lean_object* v_inst_2_, lean_object* v_inst_3_, lean_object* v_n_4_){
_start:
{
lean_object* v_ofNat_5_; lean_object* v_sqrt_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v_ofNat_5_ = lean_ctor_get(v_inst_3_, 0);
lean_inc(v_ofNat_5_);
v_sqrt_6_ = lean_ctor_get(v_inst_3_, 1);
lean_inc(v_sqrt_6_);
lean_dec_ref(v_inst_3_);
v___x_7_ = lean_apply_1(v_ofNat_5_, v_n_4_);
v___x_8_ = lean_apply_1(v_sqrt_6_, v___x_7_);
v___x_9_ = lean_apply_2(v_inst_2_, v_inst_1_, v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq(lean_object* v_00_u03b1_10_, lean_object* v_inst_11_, lean_object* v_inst_12_, lean_object* v_inst_13_, lean_object* v_n_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_11_, v_inst_12_, v_inst_13_, v_n_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(lean_object* v_inst_16_, lean_object* v_inst_17_, lean_object* v_inst_18_, lean_object* v_n_19_){
_start:
{
lean_object* v_ofNat_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v_ofNat_20_ = lean_ctor_get(v_inst_18_, 0);
lean_inc(v_ofNat_20_);
lean_dec_ref(v_inst_18_);
v___x_21_ = lean_apply_1(v_ofNat_20_, v_n_19_);
v___x_22_ = lean_apply_2(v_inst_17_, v_inst_16_, v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn(lean_object* v_00_u03b1_23_, lean_object* v_inst_24_, lean_object* v_inst_25_, lean_object* v_inst_26_, lean_object* v_n_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_24_, v_inst_25_, v_inst_26_, v_n_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___redArg(lean_object* v_inst_29_, lean_object* v_inst_30_, lean_object* v_inst_31_, lean_object* v_inst_32_, lean_object* v_inst_33_, lean_object* v_inst_34_, lean_object* v_n_35_, lean_object* v_W_36_, lean_object* v_H_37_, lean_object* v_p_38_, lean_object* v_a_39_){
_start:
{
lean_object* v_WQ_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v_WQ_40_ = lean_ctor_get(v_W_36_, 0);
lean_inc(v_WQ_40_);
lean_dec_ref(v_W_36_);
lean_inc(v_n_35_);
v___x_41_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_30_, v_inst_33_, v_inst_34_, v_n_35_);
v___x_42_ = lean_apply_1(v_H_37_, v_p_38_);
v___x_43_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_29_, v_inst_31_, v_inst_32_, v_n_35_, v___x_41_, v_WQ_40_, v___x_42_, v_a_39_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ(lean_object* v_00_u03b1_44_, lean_object* v_inst_45_, lean_object* v_inst_46_, lean_object* v_inst_47_, lean_object* v_inst_48_, lean_object* v_inst_49_, lean_object* v_inst_50_, lean_object* v_S_51_, lean_object* v_n_52_, lean_object* v_W_53_, lean_object* v_H_54_, lean_object* v_p_55_, lean_object* v_a_56_){
_start:
{
lean_object* v___x_57_; 
v___x_57_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___redArg(v_inst_45_, v_inst_46_, v_inst_47_, v_inst_48_, v_inst_49_, v_inst_50_, v_n_52_, v_W_53_, v_H_54_, v_p_55_, v_a_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___boxed(lean_object* v_00_u03b1_58_, lean_object* v_inst_59_, lean_object* v_inst_60_, lean_object* v_inst_61_, lean_object* v_inst_62_, lean_object* v_inst_63_, lean_object* v_inst_64_, lean_object* v_S_65_, lean_object* v_n_66_, lean_object* v_W_67_, lean_object* v_H_68_, lean_object* v_p_69_, lean_object* v_a_70_){
_start:
{
lean_object* v_res_71_; 
v_res_71_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ(v_00_u03b1_58_, v_inst_59_, v_inst_60_, v_inst_61_, v_inst_62_, v_inst_63_, v_inst_64_, v_S_65_, v_n_66_, v_W_67_, v_H_68_, v_p_69_, v_a_70_);
lean_dec(v_S_65_);
return v_res_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___redArg(lean_object* v_inst_72_, lean_object* v_inst_73_, lean_object* v_inst_74_, lean_object* v_inst_75_, lean_object* v_inst_76_, lean_object* v_inst_77_, lean_object* v_n_78_, lean_object* v_W_79_, lean_object* v_H_80_, lean_object* v_p_81_, lean_object* v_a_82_){
_start:
{
lean_object* v_WK_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v_WK_83_ = lean_ctor_get(v_W_79_, 1);
lean_inc(v_WK_83_);
lean_dec_ref(v_W_79_);
lean_inc(v_n_78_);
v___x_84_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_73_, v_inst_76_, v_inst_77_, v_n_78_);
v___x_85_ = lean_apply_1(v_H_80_, v_p_81_);
v___x_86_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_72_, v_inst_74_, v_inst_75_, v_n_78_, v___x_84_, v_WK_83_, v___x_85_, v_a_82_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK(lean_object* v_00_u03b1_87_, lean_object* v_inst_88_, lean_object* v_inst_89_, lean_object* v_inst_90_, lean_object* v_inst_91_, lean_object* v_inst_92_, lean_object* v_inst_93_, lean_object* v_S_94_, lean_object* v_n_95_, lean_object* v_W_96_, lean_object* v_H_97_, lean_object* v_p_98_, lean_object* v_a_99_){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___redArg(v_inst_88_, v_inst_89_, v_inst_90_, v_inst_91_, v_inst_92_, v_inst_93_, v_n_95_, v_W_96_, v_H_97_, v_p_98_, v_a_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___boxed(lean_object* v_00_u03b1_101_, lean_object* v_inst_102_, lean_object* v_inst_103_, lean_object* v_inst_104_, lean_object* v_inst_105_, lean_object* v_inst_106_, lean_object* v_inst_107_, lean_object* v_S_108_, lean_object* v_n_109_, lean_object* v_W_110_, lean_object* v_H_111_, lean_object* v_p_112_, lean_object* v_a_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK(v_00_u03b1_101_, v_inst_102_, v_inst_103_, v_inst_104_, v_inst_105_, v_inst_106_, v_inst_107_, v_S_108_, v_n_109_, v_W_110_, v_H_111_, v_p_112_, v_a_113_);
lean_dec(v_S_108_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___redArg(lean_object* v_inst_115_, lean_object* v_inst_116_, lean_object* v_inst_117_, lean_object* v_inst_118_, lean_object* v_inst_119_, lean_object* v_inst_120_, lean_object* v_n_121_, lean_object* v_W_122_, lean_object* v_H_123_, lean_object* v_p_124_, lean_object* v_a_125_){
_start:
{
lean_object* v_WV_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
v_WV_126_ = lean_ctor_get(v_W_122_, 2);
lean_inc(v_WV_126_);
lean_dec_ref(v_W_122_);
lean_inc(v_n_121_);
v___x_127_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_116_, v_inst_119_, v_inst_120_, v_n_121_);
v___x_128_ = lean_apply_1(v_H_123_, v_p_124_);
v___x_129_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_115_, v_inst_117_, v_inst_118_, v_n_121_, v___x_127_, v_WV_126_, v___x_128_, v_a_125_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV(lean_object* v_00_u03b1_130_, lean_object* v_inst_131_, lean_object* v_inst_132_, lean_object* v_inst_133_, lean_object* v_inst_134_, lean_object* v_inst_135_, lean_object* v_inst_136_, lean_object* v_S_137_, lean_object* v_n_138_, lean_object* v_W_139_, lean_object* v_H_140_, lean_object* v_p_141_, lean_object* v_a_142_){
_start:
{
lean_object* v___x_143_; 
v___x_143_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___redArg(v_inst_131_, v_inst_132_, v_inst_133_, v_inst_134_, v_inst_135_, v_inst_136_, v_n_138_, v_W_139_, v_H_140_, v_p_141_, v_a_142_);
return v___x_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___boxed(lean_object* v_00_u03b1_144_, lean_object* v_inst_145_, lean_object* v_inst_146_, lean_object* v_inst_147_, lean_object* v_inst_148_, lean_object* v_inst_149_, lean_object* v_inst_150_, lean_object* v_S_151_, lean_object* v_n_152_, lean_object* v_W_153_, lean_object* v_H_154_, lean_object* v_p_155_, lean_object* v_a_156_){
_start:
{
lean_object* v_res_157_; 
v_res_157_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV(v_00_u03b1_144_, v_inst_145_, v_inst_146_, v_inst_147_, v_inst_148_, v_inst_149_, v_inst_150_, v_S_151_, v_n_152_, v_W_153_, v_H_154_, v_p_155_, v_a_156_);
lean_dec(v_S_151_);
return v_res_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___redArg(lean_object* v_inst_158_, lean_object* v_inst_159_, lean_object* v_inst_160_, lean_object* v_inst_161_, lean_object* v_inst_162_, lean_object* v_inst_163_, lean_object* v_S_164_, lean_object* v_n_165_, lean_object* v_W_166_, lean_object* v_H_167_, lean_object* v_a_168_, lean_object* v_a_169_){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; 
lean_inc_n(v_n_165_, 3);
lean_inc_ref_n(v_inst_163_, 2);
lean_inc_n(v_inst_162_, 2);
lean_inc_n(v_inst_159_, 2);
v___x_170_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_159_, v_inst_162_, v_inst_163_, v_n_165_);
lean_inc(v_H_167_);
lean_inc_ref(v_W_166_);
lean_inc(v_S_164_);
lean_inc_n(v_inst_161_, 2);
lean_inc_n(v_inst_160_, 2);
lean_inc_n(v_inst_158_, 2);
v___x_171_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___boxed), 13, 11);
lean_closure_set(v___x_171_, 0, lean_box(0));
lean_closure_set(v___x_171_, 1, v_inst_158_);
lean_closure_set(v___x_171_, 2, v_inst_159_);
lean_closure_set(v___x_171_, 3, v_inst_160_);
lean_closure_set(v___x_171_, 4, v_inst_161_);
lean_closure_set(v___x_171_, 5, v_inst_162_);
lean_closure_set(v___x_171_, 6, v_inst_163_);
lean_closure_set(v___x_171_, 7, v_S_164_);
lean_closure_set(v___x_171_, 8, v_n_165_);
lean_closure_set(v___x_171_, 9, v_W_166_);
lean_closure_set(v___x_171_, 10, v_H_167_);
v___x_172_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___boxed), 13, 11);
lean_closure_set(v___x_172_, 0, lean_box(0));
lean_closure_set(v___x_172_, 1, v_inst_158_);
lean_closure_set(v___x_172_, 2, v_inst_159_);
lean_closure_set(v___x_172_, 3, v_inst_160_);
lean_closure_set(v___x_172_, 4, v_inst_161_);
lean_closure_set(v___x_172_, 5, v_inst_162_);
lean_closure_set(v___x_172_, 6, v_inst_163_);
lean_closure_set(v___x_172_, 7, v_S_164_);
lean_closure_set(v___x_172_, 8, v_n_165_);
lean_closure_set(v___x_172_, 9, v_W_166_);
lean_closure_set(v___x_172_, 10, v_H_167_);
v___x_173_ = lp_TensorEngine_TensorEngine_Ops_contract___redArg(v_inst_158_, v_inst_160_, v_inst_161_, v_n_165_, v___x_170_, v___x_171_, v___x_172_, v_a_168_, v_a_169_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc(lean_object* v_00_u03b1_174_, lean_object* v_inst_175_, lean_object* v_inst_176_, lean_object* v_inst_177_, lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_inst_180_, lean_object* v_S_181_, lean_object* v_n_182_, lean_object* v_W_183_, lean_object* v_H_184_, lean_object* v_a_185_, lean_object* v_a_186_){
_start:
{
lean_object* v___x_187_; 
v___x_187_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___redArg(v_inst_175_, v_inst_176_, v_inst_177_, v_inst_178_, v_inst_179_, v_inst_180_, v_S_181_, v_n_182_, v_W_183_, v_H_184_, v_a_185_, v_a_186_);
return v___x_187_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___redArg(lean_object* v_inst_188_, lean_object* v_inst_189_, lean_object* v_inst_190_, lean_object* v_inst_191_, lean_object* v_inst_192_, lean_object* v_inst_193_, lean_object* v_inst_194_, lean_object* v_inst_195_, lean_object* v_S_196_, lean_object* v_n_197_, lean_object* v_W_198_, lean_object* v_H_199_, lean_object* v_a_200_, lean_object* v_a_201_){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; 
lean_inc(v_S_196_);
lean_inc_ref(v_inst_195_);
lean_inc(v_inst_193_);
lean_inc(v_inst_190_);
lean_inc(v_inst_188_);
v___x_202_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc), 13, 11);
lean_closure_set(v___x_202_, 0, lean_box(0));
lean_closure_set(v___x_202_, 1, v_inst_188_);
lean_closure_set(v___x_202_, 2, v_inst_189_);
lean_closure_set(v___x_202_, 3, v_inst_190_);
lean_closure_set(v___x_202_, 4, v_inst_192_);
lean_closure_set(v___x_202_, 5, v_inst_193_);
lean_closure_set(v___x_202_, 6, v_inst_195_);
lean_closure_set(v___x_202_, 7, v_S_196_);
lean_closure_set(v___x_202_, 8, v_n_197_);
lean_closure_set(v___x_202_, 9, v_W_198_);
lean_closure_set(v___x_202_, 10, v_H_199_);
v___x_203_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___redArg(v_inst_188_, v_inst_190_, v_inst_191_, v_inst_193_, v_inst_194_, v_inst_195_, v_S_196_, v___x_202_, v_a_200_, v_a_201_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP(lean_object* v_00_u03b1_204_, lean_object* v_inst_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_inst_208_, lean_object* v_inst_209_, lean_object* v_inst_210_, lean_object* v_inst_211_, lean_object* v_inst_212_, lean_object* v_S_213_, lean_object* v_n_214_, lean_object* v_W_215_, lean_object* v_H_216_, lean_object* v_a_217_, lean_object* v_a_218_){
_start:
{
lean_object* v___x_219_; 
v___x_219_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___redArg(v_inst_205_, v_inst_206_, v_inst_207_, v_inst_208_, v_inst_209_, v_inst_210_, v_inst_211_, v_inst_212_, v_S_213_, v_n_214_, v_W_215_, v_H_216_, v_a_217_, v_a_218_);
return v___x_219_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___redArg(lean_object* v_inst_220_, lean_object* v_inst_221_, lean_object* v_inst_222_, lean_object* v_inst_223_, lean_object* v_inst_224_, lean_object* v_inst_225_, lean_object* v_inst_226_, lean_object* v_inst_227_, lean_object* v_S_228_, lean_object* v_n_229_, lean_object* v_W_230_, lean_object* v_H_231_, lean_object* v_a_232_, lean_object* v_a_233_){
_start:
{
lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; 
lean_inc(v_H_231_);
lean_inc_ref(v_W_230_);
lean_inc(v_n_229_);
lean_inc_n(v_S_228_, 2);
lean_inc_ref(v_inst_227_);
lean_inc(v_inst_225_);
lean_inc_n(v_inst_224_, 2);
lean_inc_n(v_inst_222_, 2);
lean_inc(v_inst_221_);
lean_inc_n(v_inst_220_, 2);
v___x_234_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP), 15, 13);
lean_closure_set(v___x_234_, 0, lean_box(0));
lean_closure_set(v___x_234_, 1, v_inst_220_);
lean_closure_set(v___x_234_, 2, v_inst_221_);
lean_closure_set(v___x_234_, 3, v_inst_222_);
lean_closure_set(v___x_234_, 4, v_inst_223_);
lean_closure_set(v___x_234_, 5, v_inst_224_);
lean_closure_set(v___x_234_, 6, v_inst_225_);
lean_closure_set(v___x_234_, 7, v_inst_226_);
lean_closure_set(v___x_234_, 8, v_inst_227_);
lean_closure_set(v___x_234_, 9, v_S_228_);
lean_closure_set(v___x_234_, 10, v_n_229_);
lean_closure_set(v___x_234_, 11, v_W_230_);
lean_closure_set(v___x_234_, 12, v_H_231_);
v___x_235_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___boxed), 13, 11);
lean_closure_set(v___x_235_, 0, lean_box(0));
lean_closure_set(v___x_235_, 1, v_inst_220_);
lean_closure_set(v___x_235_, 2, v_inst_221_);
lean_closure_set(v___x_235_, 3, v_inst_222_);
lean_closure_set(v___x_235_, 4, v_inst_224_);
lean_closure_set(v___x_235_, 5, v_inst_225_);
lean_closure_set(v___x_235_, 6, v_inst_227_);
lean_closure_set(v___x_235_, 7, v_S_228_);
lean_closure_set(v___x_235_, 8, v_n_229_);
lean_closure_set(v___x_235_, 9, v_W_230_);
lean_closure_set(v___x_235_, 10, v_H_231_);
v___x_236_ = lp_TensorEngine_TensorEngine_Ops_attendMap___redArg(v_inst_220_, v_inst_222_, v_inst_224_, v_S_228_, v___x_234_, v___x_235_, v_a_232_, v_a_233_);
return v___x_236_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA(lean_object* v_00_u03b1_237_, lean_object* v_inst_238_, lean_object* v_inst_239_, lean_object* v_inst_240_, lean_object* v_inst_241_, lean_object* v_inst_242_, lean_object* v_inst_243_, lean_object* v_inst_244_, lean_object* v_inst_245_, lean_object* v_S_246_, lean_object* v_n_247_, lean_object* v_W_248_, lean_object* v_H_249_, lean_object* v_a_250_, lean_object* v_a_251_){
_start:
{
lean_object* v___x_252_; 
v___x_252_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___redArg(v_inst_238_, v_inst_239_, v_inst_240_, v_inst_241_, v_inst_242_, v_inst_243_, v_inst_244_, v_inst_245_, v_S_246_, v_n_247_, v_W_248_, v_H_249_, v_a_250_, v_a_251_);
return v___x_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___redArg(lean_object* v_inst_253_, lean_object* v_inst_254_, lean_object* v_inst_255_, lean_object* v_inst_256_, lean_object* v_inst_257_, lean_object* v_inst_258_, lean_object* v_inst_259_, lean_object* v_inst_260_, lean_object* v_S_261_, lean_object* v_n_262_, lean_object* v_W_263_, lean_object* v_H_264_, lean_object* v_p_265_, lean_object* v_a_266_){
_start:
{
lean_object* v_WO_267_; lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
v_WO_267_ = lean_ctor_get(v_W_263_, 3);
lean_inc(v_WO_267_);
lean_inc_n(v_n_262_, 2);
lean_inc_ref(v_inst_260_);
lean_inc(v_inst_258_);
lean_inc(v_inst_254_);
v___x_268_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_254_, v_inst_258_, v_inst_260_, v_n_262_);
lean_inc(v_inst_257_);
lean_inc(v_inst_255_);
lean_inc(v_inst_253_);
v___x_269_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA), 15, 14);
lean_closure_set(v___x_269_, 0, lean_box(0));
lean_closure_set(v___x_269_, 1, v_inst_253_);
lean_closure_set(v___x_269_, 2, v_inst_254_);
lean_closure_set(v___x_269_, 3, v_inst_255_);
lean_closure_set(v___x_269_, 4, v_inst_256_);
lean_closure_set(v___x_269_, 5, v_inst_257_);
lean_closure_set(v___x_269_, 6, v_inst_258_);
lean_closure_set(v___x_269_, 7, v_inst_259_);
lean_closure_set(v___x_269_, 8, v_inst_260_);
lean_closure_set(v___x_269_, 9, v_S_261_);
lean_closure_set(v___x_269_, 10, v_n_262_);
lean_closure_set(v___x_269_, 11, v_W_263_);
lean_closure_set(v___x_269_, 12, v_H_264_);
lean_closure_set(v___x_269_, 13, v_p_265_);
v___x_270_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_253_, v_inst_255_, v_inst_257_, v_n_262_, v___x_268_, v_WO_267_, v___x_269_, v_a_266_);
return v___x_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY(lean_object* v_00_u03b1_271_, lean_object* v_inst_272_, lean_object* v_inst_273_, lean_object* v_inst_274_, lean_object* v_inst_275_, lean_object* v_inst_276_, lean_object* v_inst_277_, lean_object* v_inst_278_, lean_object* v_inst_279_, lean_object* v_S_280_, lean_object* v_n_281_, lean_object* v_W_282_, lean_object* v_H_283_, lean_object* v_p_284_, lean_object* v_a_285_){
_start:
{
lean_object* v___x_286_; 
v___x_286_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___redArg(v_inst_272_, v_inst_273_, v_inst_274_, v_inst_275_, v_inst_276_, v_inst_277_, v_inst_278_, v_inst_279_, v_S_280_, v_n_281_, v_W_282_, v_H_283_, v_p_284_, v_a_285_);
return v___x_286_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0(lean_object* v_W_287_, lean_object* v_x_288_, lean_object* v___y_289_){
_start:
{
lean_object* v_v_290_; lean_object* v___x_291_; 
v_v_290_ = lean_ctor_get(v_W_287_, 4);
lean_inc(v_v_290_);
lean_dec_ref(v_W_287_);
v___x_291_ = lean_apply_1(v_v_290_, v___y_289_);
return v___x_291_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0___boxed(lean_object* v_W_292_, lean_object* v_x_293_, lean_object* v___y_294_){
_start:
{
lean_object* v_res_295_; 
v_res_295_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0(v_W_292_, v_x_293_, v___y_294_);
lean_dec(v_x_293_);
return v_res_295_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0(void){
_start:
{
lean_object* v___x_296_; lean_object* v___x_297_; lean_object* v___x_298_; 
v___x_296_ = lean_unsigned_to_nat(1u);
v___x_297_ = lean_unsigned_to_nat(0u);
v___x_298_ = lean_nat_mod(v___x_297_, v___x_296_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg(lean_object* v_inst_299_, lean_object* v_inst_300_, lean_object* v_inst_301_, lean_object* v_inst_302_, lean_object* v_inst_303_, lean_object* v_inst_304_, lean_object* v_inst_305_, lean_object* v_inst_306_, lean_object* v_S_307_, lean_object* v_n_308_, lean_object* v_W_309_, lean_object* v_H_310_, lean_object* v_p_311_){
_start:
{
lean_object* v___f_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; 
lean_inc_ref(v_W_309_);
v___f_312_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_312_, 0, v_W_309_);
lean_inc_n(v_n_308_, 2);
lean_inc_ref(v_inst_306_);
lean_inc(v_inst_304_);
lean_inc(v_inst_300_);
v___x_313_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_300_, v_inst_304_, v_inst_306_, v_n_308_);
lean_inc(v_inst_303_);
lean_inc(v_inst_301_);
lean_inc(v_inst_299_);
v___x_314_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY), 15, 14);
lean_closure_set(v___x_314_, 0, lean_box(0));
lean_closure_set(v___x_314_, 1, v_inst_299_);
lean_closure_set(v___x_314_, 2, v_inst_300_);
lean_closure_set(v___x_314_, 3, v_inst_301_);
lean_closure_set(v___x_314_, 4, v_inst_302_);
lean_closure_set(v___x_314_, 5, v_inst_303_);
lean_closure_set(v___x_314_, 6, v_inst_304_);
lean_closure_set(v___x_314_, 7, v_inst_305_);
lean_closure_set(v___x_314_, 8, v_inst_306_);
lean_closure_set(v___x_314_, 9, v_S_307_);
lean_closure_set(v___x_314_, 10, v_n_308_);
lean_closure_set(v___x_314_, 11, v_W_309_);
lean_closure_set(v___x_314_, 12, v_H_310_);
lean_closure_set(v___x_314_, 13, v_p_311_);
v___x_315_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0);
v___x_316_ = lp_TensorEngine_TensorEngine_Ops_linear___redArg(v_inst_299_, v_inst_301_, v_inst_303_, v_n_308_, v___x_313_, v___f_312_, v___x_314_, v___x_315_);
return v___x_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF(lean_object* v_00_u03b1_317_, lean_object* v_inst_318_, lean_object* v_inst_319_, lean_object* v_inst_320_, lean_object* v_inst_321_, lean_object* v_inst_322_, lean_object* v_inst_323_, lean_object* v_inst_324_, lean_object* v_inst_325_, lean_object* v_S_326_, lean_object* v_n_327_, lean_object* v_W_328_, lean_object* v_H_329_, lean_object* v_p_330_){
_start:
{
lean_object* v___x_331_; 
v___x_331_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg(v_inst_318_, v_inst_319_, v_inst_320_, v_inst_321_, v_inst_322_, v_inst_323_, v_inst_324_, v_inst_325_, v_S_326_, v_n_327_, v_W_328_, v_H_329_, v_p_330_);
return v___x_331_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___redArg(lean_object* v_inst_332_, lean_object* v_inst_333_, lean_object* v_inst_334_, lean_object* v_inst_335_, lean_object* v_inst_336_, lean_object* v_inst_337_, lean_object* v_inst_338_, lean_object* v_inst_339_, lean_object* v_S_340_, lean_object* v_n_341_, lean_object* v_dl_342_, lean_object* v_W_343_, lean_object* v_H_344_, lean_object* v_p_345_, lean_object* v_i_346_){
_start:
{
lean_object* v_ofNat_347_; lean_object* v_v_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; 
v_ofNat_347_ = lean_ctor_get(v_inst_339_, 0);
lean_inc(v_ofNat_347_);
v_v_348_ = lean_ctor_get(v_W_343_, 4);
lean_inc(v_v_348_);
lean_inc(v_p_345_);
lean_inc(v_n_341_);
lean_inc(v_inst_337_);
lean_inc(v_inst_336_);
v___x_349_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg(v_inst_332_, v_inst_333_, v_inst_334_, v_inst_335_, v_inst_336_, v_inst_337_, v_inst_338_, v_inst_339_, v_S_340_, v_n_341_, v_W_343_, v_H_344_, v_p_345_);
v___x_350_ = lean_apply_2(v_dl_342_, v_p_345_, v___x_349_);
v___x_351_ = lean_apply_1(v_ofNat_347_, v_n_341_);
v___x_352_ = lean_apply_2(v_inst_337_, v___x_350_, v___x_351_);
v___x_353_ = lean_apply_1(v_v_348_, v_i_346_);
v___x_354_ = lean_apply_2(v_inst_336_, v___x_352_, v___x_353_);
return v___x_354_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY(lean_object* v_00_u03b1_355_, lean_object* v_inst_356_, lean_object* v_inst_357_, lean_object* v_inst_358_, lean_object* v_inst_359_, lean_object* v_inst_360_, lean_object* v_inst_361_, lean_object* v_inst_362_, lean_object* v_inst_363_, lean_object* v_S_364_, lean_object* v_n_365_, lean_object* v_dl_366_, lean_object* v_W_367_, lean_object* v_H_368_, lean_object* v_p_369_, lean_object* v_i_370_){
_start:
{
lean_object* v___x_371_; 
v___x_371_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___redArg(v_inst_356_, v_inst_357_, v_inst_358_, v_inst_359_, v_inst_360_, v_inst_361_, v_inst_362_, v_inst_363_, v_S_364_, v_n_365_, v_dl_366_, v_W_367_, v_H_368_, v_p_369_, v_i_370_);
return v___x_371_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___redArg(lean_object* v_inst_372_, lean_object* v_inst_373_, lean_object* v_inst_374_, lean_object* v_inst_375_, lean_object* v_inst_376_, lean_object* v_inst_377_, lean_object* v_inst_378_, lean_object* v_inst_379_, lean_object* v_S_380_, lean_object* v_n_381_, lean_object* v_dl_382_, lean_object* v_W_383_, lean_object* v_H_384_, lean_object* v_p_385_, lean_object* v_a_386_){
_start:
{
lean_object* v_WO_387_; lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v_WO_387_ = lean_ctor_get(v_W_383_, 3);
lean_inc(v_WO_387_);
lean_inc_n(v_n_381_, 2);
lean_inc_ref(v_inst_379_);
lean_inc(v_inst_377_);
lean_inc(v_inst_373_);
v___x_388_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_373_, v_inst_377_, v_inst_379_, v_n_381_);
lean_inc(v_inst_376_);
lean_inc(v_inst_374_);
lean_inc(v_inst_372_);
v___x_389_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY), 16, 15);
lean_closure_set(v___x_389_, 0, lean_box(0));
lean_closure_set(v___x_389_, 1, v_inst_372_);
lean_closure_set(v___x_389_, 2, v_inst_373_);
lean_closure_set(v___x_389_, 3, v_inst_374_);
lean_closure_set(v___x_389_, 4, v_inst_375_);
lean_closure_set(v___x_389_, 5, v_inst_376_);
lean_closure_set(v___x_389_, 6, v_inst_377_);
lean_closure_set(v___x_389_, 7, v_inst_378_);
lean_closure_set(v___x_389_, 8, v_inst_379_);
lean_closure_set(v___x_389_, 9, v_S_380_);
lean_closure_set(v___x_389_, 10, v_n_381_);
lean_closure_set(v___x_389_, 11, v_dl_382_);
lean_closure_set(v___x_389_, 12, v_W_383_);
lean_closure_set(v___x_389_, 13, v_H_384_);
lean_closure_set(v___x_389_, 14, v_p_385_);
v___x_390_ = lp_TensorEngine_TensorEngine_Ops_linearT___redArg(v_inst_372_, v_inst_374_, v_inst_376_, v_n_381_, v___x_388_, v_WO_387_, v___x_389_, v_a_386_);
return v___x_390_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA(lean_object* v_00_u03b1_391_, lean_object* v_inst_392_, lean_object* v_inst_393_, lean_object* v_inst_394_, lean_object* v_inst_395_, lean_object* v_inst_396_, lean_object* v_inst_397_, lean_object* v_inst_398_, lean_object* v_inst_399_, lean_object* v_S_400_, lean_object* v_n_401_, lean_object* v_dl_402_, lean_object* v_W_403_, lean_object* v_H_404_, lean_object* v_p_405_, lean_object* v_a_406_){
_start:
{
lean_object* v___x_407_; 
v___x_407_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___redArg(v_inst_392_, v_inst_393_, v_inst_394_, v_inst_395_, v_inst_396_, v_inst_397_, v_inst_398_, v_inst_399_, v_S_400_, v_n_401_, v_dl_402_, v_W_403_, v_H_404_, v_p_405_, v_a_406_);
return v___x_407_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___redArg(lean_object* v_inst_408_, lean_object* v_inst_409_, lean_object* v_inst_410_, lean_object* v_inst_411_, lean_object* v_inst_412_, lean_object* v_inst_413_, lean_object* v_inst_414_, lean_object* v_inst_415_, lean_object* v_S_416_, lean_object* v_n_417_, lean_object* v_dl_418_, lean_object* v_W_419_, lean_object* v_H_420_, lean_object* v_a_421_, lean_object* v_a_422_){
_start:
{
lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; 
lean_inc(v_H_420_);
lean_inc_ref(v_W_419_);
lean_inc(v_n_417_);
lean_inc_n(v_S_416_, 2);
lean_inc_ref(v_inst_415_);
lean_inc(v_inst_414_);
lean_inc(v_inst_413_);
lean_inc_n(v_inst_412_, 2);
lean_inc(v_inst_411_);
lean_inc_n(v_inst_410_, 2);
lean_inc(v_inst_409_);
lean_inc_n(v_inst_408_, 2);
v___x_423_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP), 15, 13);
lean_closure_set(v___x_423_, 0, lean_box(0));
lean_closure_set(v___x_423_, 1, v_inst_408_);
lean_closure_set(v___x_423_, 2, v_inst_409_);
lean_closure_set(v___x_423_, 3, v_inst_410_);
lean_closure_set(v___x_423_, 4, v_inst_411_);
lean_closure_set(v___x_423_, 5, v_inst_412_);
lean_closure_set(v___x_423_, 6, v_inst_413_);
lean_closure_set(v___x_423_, 7, v_inst_414_);
lean_closure_set(v___x_423_, 8, v_inst_415_);
lean_closure_set(v___x_423_, 9, v_S_416_);
lean_closure_set(v___x_423_, 10, v_n_417_);
lean_closure_set(v___x_423_, 11, v_W_419_);
lean_closure_set(v___x_423_, 12, v_H_420_);
v___x_424_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA), 16, 14);
lean_closure_set(v___x_424_, 0, lean_box(0));
lean_closure_set(v___x_424_, 1, v_inst_408_);
lean_closure_set(v___x_424_, 2, v_inst_409_);
lean_closure_set(v___x_424_, 3, v_inst_410_);
lean_closure_set(v___x_424_, 4, v_inst_411_);
lean_closure_set(v___x_424_, 5, v_inst_412_);
lean_closure_set(v___x_424_, 6, v_inst_413_);
lean_closure_set(v___x_424_, 7, v_inst_414_);
lean_closure_set(v___x_424_, 8, v_inst_415_);
lean_closure_set(v___x_424_, 9, v_S_416_);
lean_closure_set(v___x_424_, 10, v_n_417_);
lean_closure_set(v___x_424_, 11, v_dl_418_);
lean_closure_set(v___x_424_, 12, v_W_419_);
lean_closure_set(v___x_424_, 13, v_H_420_);
v___x_425_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg(v_inst_408_, v_inst_410_, v_inst_412_, v_S_416_, v___x_423_, v___x_424_, v_a_421_, v_a_422_);
return v___x_425_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV(lean_object* v_00_u03b1_426_, lean_object* v_inst_427_, lean_object* v_inst_428_, lean_object* v_inst_429_, lean_object* v_inst_430_, lean_object* v_inst_431_, lean_object* v_inst_432_, lean_object* v_inst_433_, lean_object* v_inst_434_, lean_object* v_S_435_, lean_object* v_n_436_, lean_object* v_dl_437_, lean_object* v_W_438_, lean_object* v_H_439_, lean_object* v_a_440_, lean_object* v_a_441_){
_start:
{
lean_object* v___x_442_; 
v___x_442_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___redArg(v_inst_427_, v_inst_428_, v_inst_429_, v_inst_430_, v_inst_431_, v_inst_432_, v_inst_433_, v_inst_434_, v_S_435_, v_n_436_, v_dl_437_, v_W_438_, v_H_439_, v_a_440_, v_a_441_);
return v___x_442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___redArg(lean_object* v_inst_443_, lean_object* v_inst_444_, lean_object* v_inst_445_, lean_object* v_inst_446_, lean_object* v_inst_447_, lean_object* v_inst_448_, lean_object* v_inst_449_, lean_object* v_inst_450_, lean_object* v_S_451_, lean_object* v_n_452_, lean_object* v_dl_453_, lean_object* v_W_454_, lean_object* v_H_455_, lean_object* v_a_456_, lean_object* v_a_457_){
_start:
{
lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; 
lean_inc(v_H_455_);
lean_inc_ref(v_W_454_);
lean_inc_n(v_n_452_, 2);
lean_inc(v_S_451_);
lean_inc_ref(v_inst_450_);
lean_inc(v_inst_448_);
lean_inc_n(v_inst_447_, 2);
lean_inc_n(v_inst_445_, 2);
lean_inc(v_inst_444_);
lean_inc_n(v_inst_443_, 2);
v___x_458_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA), 16, 14);
lean_closure_set(v___x_458_, 0, lean_box(0));
lean_closure_set(v___x_458_, 1, v_inst_443_);
lean_closure_set(v___x_458_, 2, v_inst_444_);
lean_closure_set(v___x_458_, 3, v_inst_445_);
lean_closure_set(v___x_458_, 4, v_inst_446_);
lean_closure_set(v___x_458_, 5, v_inst_447_);
lean_closure_set(v___x_458_, 6, v_inst_448_);
lean_closure_set(v___x_458_, 7, v_inst_449_);
lean_closure_set(v___x_458_, 8, v_inst_450_);
lean_closure_set(v___x_458_, 9, v_S_451_);
lean_closure_set(v___x_458_, 10, v_n_452_);
lean_closure_set(v___x_458_, 11, v_dl_453_);
lean_closure_set(v___x_458_, 12, v_W_454_);
lean_closure_set(v___x_458_, 13, v_H_455_);
v___x_459_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___boxed), 13, 11);
lean_closure_set(v___x_459_, 0, lean_box(0));
lean_closure_set(v___x_459_, 1, v_inst_443_);
lean_closure_set(v___x_459_, 2, v_inst_444_);
lean_closure_set(v___x_459_, 3, v_inst_445_);
lean_closure_set(v___x_459_, 4, v_inst_447_);
lean_closure_set(v___x_459_, 5, v_inst_448_);
lean_closure_set(v___x_459_, 6, v_inst_450_);
lean_closure_set(v___x_459_, 7, v_S_451_);
lean_closure_set(v___x_459_, 8, v_n_452_);
lean_closure_set(v___x_459_, 9, v_W_454_);
lean_closure_set(v___x_459_, 10, v_H_455_);
v___x_460_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg(v_inst_443_, v_inst_445_, v_inst_447_, v_n_452_, v___x_458_, v___x_459_, v_a_456_, v_a_457_);
return v___x_460_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm(lean_object* v_00_u03b1_461_, lean_object* v_inst_462_, lean_object* v_inst_463_, lean_object* v_inst_464_, lean_object* v_inst_465_, lean_object* v_inst_466_, lean_object* v_inst_467_, lean_object* v_inst_468_, lean_object* v_inst_469_, lean_object* v_S_470_, lean_object* v_n_471_, lean_object* v_dl_472_, lean_object* v_W_473_, lean_object* v_H_474_, lean_object* v_a_475_, lean_object* v_a_476_){
_start:
{
lean_object* v___x_477_; 
v___x_477_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___redArg(v_inst_462_, v_inst_463_, v_inst_464_, v_inst_465_, v_inst_466_, v_inst_467_, v_inst_468_, v_inst_469_, v_S_470_, v_n_471_, v_dl_472_, v_W_473_, v_H_474_, v_a_475_, v_a_476_);
return v___x_477_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___redArg(lean_object* v_inst_478_, lean_object* v_inst_479_, lean_object* v_inst_480_, lean_object* v_inst_481_, lean_object* v_inst_482_, lean_object* v_inst_483_, lean_object* v_inst_484_, lean_object* v_inst_485_, lean_object* v_S_486_, lean_object* v_n_487_, lean_object* v_dl_488_, lean_object* v_W_489_, lean_object* v_H_490_, lean_object* v_a_491_, lean_object* v_a_492_){
_start:
{
lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
lean_inc(v_H_490_);
lean_inc_ref(v_W_489_);
lean_inc(v_n_487_);
lean_inc_n(v_S_486_, 2);
lean_inc_ref_n(v_inst_485_, 2);
lean_inc_n(v_inst_483_, 2);
lean_inc_n(v_inst_482_, 2);
lean_inc_n(v_inst_480_, 2);
lean_inc(v_inst_479_);
lean_inc_n(v_inst_478_, 2);
v___x_493_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc), 13, 11);
lean_closure_set(v___x_493_, 0, lean_box(0));
lean_closure_set(v___x_493_, 1, v_inst_478_);
lean_closure_set(v___x_493_, 2, v_inst_479_);
lean_closure_set(v___x_493_, 3, v_inst_480_);
lean_closure_set(v___x_493_, 4, v_inst_482_);
lean_closure_set(v___x_493_, 5, v_inst_483_);
lean_closure_set(v___x_493_, 6, v_inst_485_);
lean_closure_set(v___x_493_, 7, v_S_486_);
lean_closure_set(v___x_493_, 8, v_n_487_);
lean_closure_set(v___x_493_, 9, v_W_489_);
lean_closure_set(v___x_493_, 10, v_H_490_);
lean_inc(v_inst_484_);
lean_inc(v_inst_481_);
v___x_494_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm), 16, 14);
lean_closure_set(v___x_494_, 0, lean_box(0));
lean_closure_set(v___x_494_, 1, v_inst_478_);
lean_closure_set(v___x_494_, 2, v_inst_479_);
lean_closure_set(v___x_494_, 3, v_inst_480_);
lean_closure_set(v___x_494_, 4, v_inst_481_);
lean_closure_set(v___x_494_, 5, v_inst_482_);
lean_closure_set(v___x_494_, 6, v_inst_483_);
lean_closure_set(v___x_494_, 7, v_inst_484_);
lean_closure_set(v___x_494_, 8, v_inst_485_);
lean_closure_set(v___x_494_, 9, v_S_486_);
lean_closure_set(v___x_494_, 10, v_n_487_);
lean_closure_set(v___x_494_, 11, v_dl_488_);
lean_closure_set(v___x_494_, 12, v_W_489_);
lean_closure_set(v___x_494_, 13, v_H_490_);
v___x_495_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___redArg(v_inst_478_, v_inst_480_, v_inst_481_, v_inst_482_, v_inst_483_, v_inst_484_, v_inst_485_, v_S_486_, v___x_493_, v___x_494_, v_a_491_, v_a_492_);
return v___x_495_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc(lean_object* v_00_u03b1_496_, lean_object* v_inst_497_, lean_object* v_inst_498_, lean_object* v_inst_499_, lean_object* v_inst_500_, lean_object* v_inst_501_, lean_object* v_inst_502_, lean_object* v_inst_503_, lean_object* v_inst_504_, lean_object* v_S_505_, lean_object* v_n_506_, lean_object* v_dl_507_, lean_object* v_W_508_, lean_object* v_H_509_, lean_object* v_a_510_, lean_object* v_a_511_){
_start:
{
lean_object* v___x_512_; 
v___x_512_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___redArg(v_inst_497_, v_inst_498_, v_inst_499_, v_inst_500_, v_inst_501_, v_inst_502_, v_inst_503_, v_inst_504_, v_S_505_, v_n_506_, v_dl_507_, v_W_508_, v_H_509_, v_a_510_, v_a_511_);
return v___x_512_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___redArg(lean_object* v_inst_513_, lean_object* v_inst_514_, lean_object* v_inst_515_, lean_object* v_inst_516_, lean_object* v_inst_517_, lean_object* v_inst_518_, lean_object* v_inst_519_, lean_object* v_inst_520_, lean_object* v_S_521_, lean_object* v_n_522_, lean_object* v_dl_523_, lean_object* v_W_524_, lean_object* v_H_525_, lean_object* v_a_526_, lean_object* v_a_527_){
_start:
{
lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; 
lean_inc_n(v_n_522_, 2);
lean_inc_ref_n(v_inst_520_, 2);
lean_inc_n(v_inst_518_, 2);
lean_inc_n(v_inst_514_, 2);
v___x_528_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_514_, v_inst_518_, v_inst_520_, v_n_522_);
lean_inc(v_H_525_);
lean_inc_ref(v_W_524_);
lean_inc_n(v_S_521_, 2);
lean_inc_n(v_inst_517_, 2);
lean_inc_n(v_inst_515_, 2);
lean_inc_n(v_inst_513_, 2);
v___x_529_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc), 16, 14);
lean_closure_set(v___x_529_, 0, lean_box(0));
lean_closure_set(v___x_529_, 1, v_inst_513_);
lean_closure_set(v___x_529_, 2, v_inst_514_);
lean_closure_set(v___x_529_, 3, v_inst_515_);
lean_closure_set(v___x_529_, 4, v_inst_516_);
lean_closure_set(v___x_529_, 5, v_inst_517_);
lean_closure_set(v___x_529_, 6, v_inst_518_);
lean_closure_set(v___x_529_, 7, v_inst_519_);
lean_closure_set(v___x_529_, 8, v_inst_520_);
lean_closure_set(v___x_529_, 9, v_S_521_);
lean_closure_set(v___x_529_, 10, v_n_522_);
lean_closure_set(v___x_529_, 11, v_dl_523_);
lean_closure_set(v___x_529_, 12, v_W_524_);
lean_closure_set(v___x_529_, 13, v_H_525_);
v___x_530_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___boxed), 13, 11);
lean_closure_set(v___x_530_, 0, lean_box(0));
lean_closure_set(v___x_530_, 1, v_inst_513_);
lean_closure_set(v___x_530_, 2, v_inst_514_);
lean_closure_set(v___x_530_, 3, v_inst_515_);
lean_closure_set(v___x_530_, 4, v_inst_517_);
lean_closure_set(v___x_530_, 5, v_inst_518_);
lean_closure_set(v___x_530_, 6, v_inst_520_);
lean_closure_set(v___x_530_, 7, v_S_521_);
lean_closure_set(v___x_530_, 8, v_n_522_);
lean_closure_set(v___x_530_, 9, v_W_524_);
lean_closure_set(v___x_530_, 10, v_H_525_);
v___x_531_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg(v_inst_513_, v_inst_515_, v_inst_517_, v_S_521_, v___x_528_, v___x_529_, v___x_530_, v_a_526_, v_a_527_);
return v___x_531_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ(lean_object* v_00_u03b1_532_, lean_object* v_inst_533_, lean_object* v_inst_534_, lean_object* v_inst_535_, lean_object* v_inst_536_, lean_object* v_inst_537_, lean_object* v_inst_538_, lean_object* v_inst_539_, lean_object* v_inst_540_, lean_object* v_S_541_, lean_object* v_n_542_, lean_object* v_dl_543_, lean_object* v_W_544_, lean_object* v_H_545_, lean_object* v_a_546_, lean_object* v_a_547_){
_start:
{
lean_object* v___x_548_; 
v___x_548_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___redArg(v_inst_533_, v_inst_534_, v_inst_535_, v_inst_536_, v_inst_537_, v_inst_538_, v_inst_539_, v_inst_540_, v_S_541_, v_n_542_, v_dl_543_, v_W_544_, v_H_545_, v_a_546_, v_a_547_);
return v___x_548_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___redArg(lean_object* v_inst_549_, lean_object* v_inst_550_, lean_object* v_inst_551_, lean_object* v_inst_552_, lean_object* v_inst_553_, lean_object* v_inst_554_, lean_object* v_inst_555_, lean_object* v_inst_556_, lean_object* v_S_557_, lean_object* v_n_558_, lean_object* v_dl_559_, lean_object* v_W_560_, lean_object* v_H_561_, lean_object* v_a_562_, lean_object* v_a_563_){
_start:
{
lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; 
lean_inc_n(v_n_558_, 2);
lean_inc_ref_n(v_inst_556_, 2);
lean_inc_n(v_inst_554_, 2);
lean_inc_n(v_inst_550_, 2);
v___x_564_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_550_, v_inst_554_, v_inst_556_, v_n_558_);
lean_inc(v_H_561_);
lean_inc_ref(v_W_560_);
lean_inc_n(v_S_557_, 2);
lean_inc_n(v_inst_553_, 2);
lean_inc_n(v_inst_551_, 2);
lean_inc_n(v_inst_549_, 2);
v___x_565_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc), 16, 14);
lean_closure_set(v___x_565_, 0, lean_box(0));
lean_closure_set(v___x_565_, 1, v_inst_549_);
lean_closure_set(v___x_565_, 2, v_inst_550_);
lean_closure_set(v___x_565_, 3, v_inst_551_);
lean_closure_set(v___x_565_, 4, v_inst_552_);
lean_closure_set(v___x_565_, 5, v_inst_553_);
lean_closure_set(v___x_565_, 6, v_inst_554_);
lean_closure_set(v___x_565_, 7, v_inst_555_);
lean_closure_set(v___x_565_, 8, v_inst_556_);
lean_closure_set(v___x_565_, 9, v_S_557_);
lean_closure_set(v___x_565_, 10, v_n_558_);
lean_closure_set(v___x_565_, 11, v_dl_559_);
lean_closure_set(v___x_565_, 12, v_W_560_);
lean_closure_set(v___x_565_, 13, v_H_561_);
v___x_566_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___boxed), 13, 11);
lean_closure_set(v___x_566_, 0, lean_box(0));
lean_closure_set(v___x_566_, 1, v_inst_549_);
lean_closure_set(v___x_566_, 2, v_inst_550_);
lean_closure_set(v___x_566_, 3, v_inst_551_);
lean_closure_set(v___x_566_, 4, v_inst_553_);
lean_closure_set(v___x_566_, 5, v_inst_554_);
lean_closure_set(v___x_566_, 6, v_inst_556_);
lean_closure_set(v___x_566_, 7, v_S_557_);
lean_closure_set(v___x_566_, 8, v_n_558_);
lean_closure_set(v___x_566_, 9, v_W_560_);
lean_closure_set(v___x_566_, 10, v_H_561_);
v___x_567_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg(v_inst_549_, v_inst_551_, v_inst_553_, v_S_557_, v___x_564_, v___x_565_, v___x_566_, v_a_562_, v_a_563_);
return v___x_567_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK(lean_object* v_00_u03b1_568_, lean_object* v_inst_569_, lean_object* v_inst_570_, lean_object* v_inst_571_, lean_object* v_inst_572_, lean_object* v_inst_573_, lean_object* v_inst_574_, lean_object* v_inst_575_, lean_object* v_inst_576_, lean_object* v_S_577_, lean_object* v_n_578_, lean_object* v_dl_579_, lean_object* v_W_580_, lean_object* v_H_581_, lean_object* v_a_582_, lean_object* v_a_583_){
_start:
{
lean_object* v___x_584_; 
v___x_584_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___redArg(v_inst_569_, v_inst_570_, v_inst_571_, v_inst_572_, v_inst_573_, v_inst_574_, v_inst_575_, v_inst_576_, v_S_577_, v_n_578_, v_dl_579_, v_W_580_, v_H_581_, v_a_582_, v_a_583_);
return v___x_584_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg___lam__0(lean_object* v_inst_585_, lean_object* v_inst_586_, lean_object* v_inst_587_, lean_object* v_inst_588_, lean_object* v_inst_589_, lean_object* v_inst_590_, lean_object* v_inst_591_, lean_object* v_inst_592_, lean_object* v_S_593_, lean_object* v_n_594_, lean_object* v_dl_595_, lean_object* v_W_596_, lean_object* v_H_597_, lean_object* v_i_598_, lean_object* v_j_599_, lean_object* v_p_600_){
_start:
{
lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; 
lean_inc(v_p_600_);
lean_inc(v_H_597_);
lean_inc(v_n_594_);
lean_inc_ref(v_inst_592_);
lean_inc(v_inst_590_);
lean_inc_n(v_inst_589_, 2);
lean_inc(v_inst_586_);
v___x_601_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___redArg(v_inst_585_, v_inst_586_, v_inst_587_, v_inst_588_, v_inst_589_, v_inst_590_, v_inst_591_, v_inst_592_, v_S_593_, v_n_594_, v_dl_595_, v_W_596_, v_H_597_, v_p_600_, v_i_598_);
v___x_602_ = lean_apply_2(v_H_597_, v_p_600_, v_j_599_);
v___x_603_ = lean_apply_2(v_inst_589_, v___x_601_, v___x_602_);
v___x_604_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_586_, v_inst_590_, v_inst_592_, v_n_594_);
v___x_605_ = lean_apply_2(v_inst_589_, v___x_603_, v___x_604_);
return v___x_605_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg(lean_object* v_inst_606_, lean_object* v_inst_607_, lean_object* v_inst_608_, lean_object* v_inst_609_, lean_object* v_inst_610_, lean_object* v_inst_611_, lean_object* v_inst_612_, lean_object* v_inst_613_, lean_object* v_S_614_, lean_object* v_n_615_, lean_object* v_dl_616_, lean_object* v_W_617_, lean_object* v_H_618_, lean_object* v_i_619_, lean_object* v_j_620_){
_start:
{
lean_object* v___f_621_; lean_object* v___x_622_; 
lean_inc(v_S_614_);
lean_inc(v_inst_608_);
lean_inc(v_inst_606_);
v___f_621_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg___lam__0), 16, 15);
lean_closure_set(v___f_621_, 0, v_inst_606_);
lean_closure_set(v___f_621_, 1, v_inst_607_);
lean_closure_set(v___f_621_, 2, v_inst_608_);
lean_closure_set(v___f_621_, 3, v_inst_609_);
lean_closure_set(v___f_621_, 4, v_inst_610_);
lean_closure_set(v___f_621_, 5, v_inst_611_);
lean_closure_set(v___f_621_, 6, v_inst_612_);
lean_closure_set(v___f_621_, 7, v_inst_613_);
lean_closure_set(v___f_621_, 8, v_S_614_);
lean_closure_set(v___f_621_, 9, v_n_615_);
lean_closure_set(v___f_621_, 10, v_dl_616_);
lean_closure_set(v___f_621_, 11, v_W_617_);
lean_closure_set(v___f_621_, 12, v_H_618_);
lean_closure_set(v___f_621_, 13, v_i_619_);
lean_closure_set(v___f_621_, 14, v_j_620_);
v___x_622_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_606_, v_inst_608_, v_S_614_, v___f_621_);
return v___x_622_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ(lean_object* v_00_u03b1_623_, lean_object* v_inst_624_, lean_object* v_inst_625_, lean_object* v_inst_626_, lean_object* v_inst_627_, lean_object* v_inst_628_, lean_object* v_inst_629_, lean_object* v_inst_630_, lean_object* v_inst_631_, lean_object* v_S_632_, lean_object* v_n_633_, lean_object* v_dl_634_, lean_object* v_W_635_, lean_object* v_H_636_, lean_object* v_i_637_, lean_object* v_j_638_){
_start:
{
lean_object* v___x_639_; 
v___x_639_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg(v_inst_624_, v_inst_625_, v_inst_626_, v_inst_627_, v_inst_628_, v_inst_629_, v_inst_630_, v_inst_631_, v_S_632_, v_n_633_, v_dl_634_, v_W_635_, v_H_636_, v_i_637_, v_j_638_);
return v___x_639_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg___lam__0(lean_object* v_inst_640_, lean_object* v_inst_641_, lean_object* v_inst_642_, lean_object* v_inst_643_, lean_object* v_inst_644_, lean_object* v_inst_645_, lean_object* v_inst_646_, lean_object* v_inst_647_, lean_object* v_S_648_, lean_object* v_n_649_, lean_object* v_dl_650_, lean_object* v_W_651_, lean_object* v_H_652_, lean_object* v_i_653_, lean_object* v_j_654_, lean_object* v_p_655_){
_start:
{
lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; 
lean_inc(v_p_655_);
lean_inc(v_H_652_);
lean_inc(v_n_649_);
lean_inc_ref(v_inst_647_);
lean_inc(v_inst_645_);
lean_inc_n(v_inst_644_, 2);
lean_inc(v_inst_641_);
v___x_656_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___redArg(v_inst_640_, v_inst_641_, v_inst_642_, v_inst_643_, v_inst_644_, v_inst_645_, v_inst_646_, v_inst_647_, v_S_648_, v_n_649_, v_dl_650_, v_W_651_, v_H_652_, v_p_655_, v_i_653_);
v___x_657_ = lean_apply_2(v_H_652_, v_p_655_, v_j_654_);
v___x_658_ = lean_apply_2(v_inst_644_, v___x_656_, v___x_657_);
v___x_659_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_641_, v_inst_645_, v_inst_647_, v_n_649_);
v___x_660_ = lean_apply_2(v_inst_644_, v___x_658_, v___x_659_);
return v___x_660_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg(lean_object* v_inst_661_, lean_object* v_inst_662_, lean_object* v_inst_663_, lean_object* v_inst_664_, lean_object* v_inst_665_, lean_object* v_inst_666_, lean_object* v_inst_667_, lean_object* v_inst_668_, lean_object* v_S_669_, lean_object* v_n_670_, lean_object* v_dl_671_, lean_object* v_W_672_, lean_object* v_H_673_, lean_object* v_i_674_, lean_object* v_j_675_){
_start:
{
lean_object* v___f_676_; lean_object* v___x_677_; 
lean_inc(v_S_669_);
lean_inc(v_inst_663_);
lean_inc(v_inst_661_);
v___f_676_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg___lam__0), 16, 15);
lean_closure_set(v___f_676_, 0, v_inst_661_);
lean_closure_set(v___f_676_, 1, v_inst_662_);
lean_closure_set(v___f_676_, 2, v_inst_663_);
lean_closure_set(v___f_676_, 3, v_inst_664_);
lean_closure_set(v___f_676_, 4, v_inst_665_);
lean_closure_set(v___f_676_, 5, v_inst_666_);
lean_closure_set(v___f_676_, 6, v_inst_667_);
lean_closure_set(v___f_676_, 7, v_inst_668_);
lean_closure_set(v___f_676_, 8, v_S_669_);
lean_closure_set(v___f_676_, 9, v_n_670_);
lean_closure_set(v___f_676_, 10, v_dl_671_);
lean_closure_set(v___f_676_, 11, v_W_672_);
lean_closure_set(v___f_676_, 12, v_H_673_);
lean_closure_set(v___f_676_, 13, v_i_674_);
lean_closure_set(v___f_676_, 14, v_j_675_);
v___x_677_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_661_, v_inst_663_, v_S_669_, v___f_676_);
return v___x_677_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK(lean_object* v_00_u03b1_678_, lean_object* v_inst_679_, lean_object* v_inst_680_, lean_object* v_inst_681_, lean_object* v_inst_682_, lean_object* v_inst_683_, lean_object* v_inst_684_, lean_object* v_inst_685_, lean_object* v_inst_686_, lean_object* v_S_687_, lean_object* v_n_688_, lean_object* v_dl_689_, lean_object* v_W_690_, lean_object* v_H_691_, lean_object* v_i_692_, lean_object* v_j_693_){
_start:
{
lean_object* v___x_694_; 
v___x_694_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg(v_inst_679_, v_inst_680_, v_inst_681_, v_inst_682_, v_inst_683_, v_inst_684_, v_inst_685_, v_inst_686_, v_S_687_, v_n_688_, v_dl_689_, v_W_690_, v_H_691_, v_i_692_, v_j_693_);
return v___x_694_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg___lam__0(lean_object* v_inst_695_, lean_object* v_inst_696_, lean_object* v_inst_697_, lean_object* v_inst_698_, lean_object* v_inst_699_, lean_object* v_inst_700_, lean_object* v_inst_701_, lean_object* v_inst_702_, lean_object* v_S_703_, lean_object* v_n_704_, lean_object* v_dl_705_, lean_object* v_W_706_, lean_object* v_H_707_, lean_object* v_i_708_, lean_object* v_j_709_, lean_object* v_p_710_){
_start:
{
lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; 
lean_inc(v_p_710_);
lean_inc(v_H_707_);
lean_inc(v_n_704_);
lean_inc_ref(v_inst_702_);
lean_inc(v_inst_700_);
lean_inc_n(v_inst_699_, 2);
lean_inc(v_inst_696_);
v___x_711_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___redArg(v_inst_695_, v_inst_696_, v_inst_697_, v_inst_698_, v_inst_699_, v_inst_700_, v_inst_701_, v_inst_702_, v_S_703_, v_n_704_, v_dl_705_, v_W_706_, v_H_707_, v_p_710_, v_i_708_);
v___x_712_ = lean_apply_2(v_H_707_, v_p_710_, v_j_709_);
v___x_713_ = lean_apply_2(v_inst_699_, v___x_711_, v___x_712_);
v___x_714_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_696_, v_inst_700_, v_inst_702_, v_n_704_);
v___x_715_ = lean_apply_2(v_inst_699_, v___x_713_, v___x_714_);
return v___x_715_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg(lean_object* v_inst_716_, lean_object* v_inst_717_, lean_object* v_inst_718_, lean_object* v_inst_719_, lean_object* v_inst_720_, lean_object* v_inst_721_, lean_object* v_inst_722_, lean_object* v_inst_723_, lean_object* v_S_724_, lean_object* v_n_725_, lean_object* v_dl_726_, lean_object* v_W_727_, lean_object* v_H_728_, lean_object* v_i_729_, lean_object* v_j_730_){
_start:
{
lean_object* v___f_731_; lean_object* v___x_732_; 
lean_inc(v_S_724_);
lean_inc(v_inst_718_);
lean_inc(v_inst_716_);
v___f_731_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg___lam__0), 16, 15);
lean_closure_set(v___f_731_, 0, v_inst_716_);
lean_closure_set(v___f_731_, 1, v_inst_717_);
lean_closure_set(v___f_731_, 2, v_inst_718_);
lean_closure_set(v___f_731_, 3, v_inst_719_);
lean_closure_set(v___f_731_, 4, v_inst_720_);
lean_closure_set(v___f_731_, 5, v_inst_721_);
lean_closure_set(v___f_731_, 6, v_inst_722_);
lean_closure_set(v___f_731_, 7, v_inst_723_);
lean_closure_set(v___f_731_, 8, v_S_724_);
lean_closure_set(v___f_731_, 9, v_n_725_);
lean_closure_set(v___f_731_, 10, v_dl_726_);
lean_closure_set(v___f_731_, 11, v_W_727_);
lean_closure_set(v___f_731_, 12, v_H_728_);
lean_closure_set(v___f_731_, 13, v_i_729_);
lean_closure_set(v___f_731_, 14, v_j_730_);
v___x_732_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_716_, v_inst_718_, v_S_724_, v___f_731_);
return v___x_732_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV(lean_object* v_00_u03b1_733_, lean_object* v_inst_734_, lean_object* v_inst_735_, lean_object* v_inst_736_, lean_object* v_inst_737_, lean_object* v_inst_738_, lean_object* v_inst_739_, lean_object* v_inst_740_, lean_object* v_inst_741_, lean_object* v_S_742_, lean_object* v_n_743_, lean_object* v_dl_744_, lean_object* v_W_745_, lean_object* v_H_746_, lean_object* v_i_747_, lean_object* v_j_748_){
_start:
{
lean_object* v___x_749_; 
v___x_749_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg(v_inst_734_, v_inst_735_, v_inst_736_, v_inst_737_, v_inst_738_, v_inst_739_, v_inst_740_, v_inst_741_, v_S_742_, v_n_743_, v_dl_744_, v_W_745_, v_H_746_, v_i_747_, v_j_748_);
return v___x_749_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg___lam__0(lean_object* v_inst_750_, lean_object* v_inst_751_, lean_object* v_inst_752_, lean_object* v_inst_753_, lean_object* v_inst_754_, lean_object* v_inst_755_, lean_object* v_inst_756_, lean_object* v_inst_757_, lean_object* v_S_758_, lean_object* v_n_759_, lean_object* v_dl_760_, lean_object* v_W_761_, lean_object* v_H_762_, lean_object* v_i_763_, lean_object* v_j_764_, lean_object* v_p_765_){
_start:
{
lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; 
lean_inc(v_p_765_);
lean_inc(v_H_762_);
lean_inc_ref(v_W_761_);
lean_inc_n(v_n_759_, 2);
lean_inc(v_S_758_);
lean_inc_ref_n(v_inst_757_, 2);
lean_inc(v_inst_756_);
lean_inc_n(v_inst_755_, 2);
lean_inc_n(v_inst_754_, 3);
lean_inc(v_inst_753_);
lean_inc(v_inst_752_);
lean_inc_n(v_inst_751_, 2);
lean_inc(v_inst_750_);
v___x_766_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___redArg(v_inst_750_, v_inst_751_, v_inst_752_, v_inst_753_, v_inst_754_, v_inst_755_, v_inst_756_, v_inst_757_, v_S_758_, v_n_759_, v_dl_760_, v_W_761_, v_H_762_, v_p_765_, v_i_763_);
v___x_767_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___redArg(v_inst_750_, v_inst_751_, v_inst_752_, v_inst_753_, v_inst_754_, v_inst_755_, v_inst_756_, v_inst_757_, v_S_758_, v_n_759_, v_W_761_, v_H_762_, v_p_765_, v_j_764_);
v___x_768_ = lean_apply_2(v_inst_754_, v___x_766_, v___x_767_);
v___x_769_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___redArg(v_inst_751_, v_inst_755_, v_inst_757_, v_n_759_);
v___x_770_ = lean_apply_2(v_inst_754_, v___x_768_, v___x_769_);
return v___x_770_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg(lean_object* v_inst_771_, lean_object* v_inst_772_, lean_object* v_inst_773_, lean_object* v_inst_774_, lean_object* v_inst_775_, lean_object* v_inst_776_, lean_object* v_inst_777_, lean_object* v_inst_778_, lean_object* v_S_779_, lean_object* v_n_780_, lean_object* v_dl_781_, lean_object* v_W_782_, lean_object* v_H_783_, lean_object* v_i_784_, lean_object* v_j_785_){
_start:
{
lean_object* v___f_786_; lean_object* v___x_787_; 
lean_inc(v_S_779_);
lean_inc(v_inst_773_);
lean_inc(v_inst_771_);
v___f_786_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg___lam__0), 16, 15);
lean_closure_set(v___f_786_, 0, v_inst_771_);
lean_closure_set(v___f_786_, 1, v_inst_772_);
lean_closure_set(v___f_786_, 2, v_inst_773_);
lean_closure_set(v___f_786_, 3, v_inst_774_);
lean_closure_set(v___f_786_, 4, v_inst_775_);
lean_closure_set(v___f_786_, 5, v_inst_776_);
lean_closure_set(v___f_786_, 6, v_inst_777_);
lean_closure_set(v___f_786_, 7, v_inst_778_);
lean_closure_set(v___f_786_, 8, v_S_779_);
lean_closure_set(v___f_786_, 9, v_n_780_);
lean_closure_set(v___f_786_, 10, v_dl_781_);
lean_closure_set(v___f_786_, 11, v_W_782_);
lean_closure_set(v___f_786_, 12, v_H_783_);
lean_closure_set(v___f_786_, 13, v_i_784_);
lean_closure_set(v___f_786_, 14, v_j_785_);
v___x_787_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_771_, v_inst_773_, v_S_779_, v___f_786_);
return v___x_787_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO(lean_object* v_00_u03b1_788_, lean_object* v_inst_789_, lean_object* v_inst_790_, lean_object* v_inst_791_, lean_object* v_inst_792_, lean_object* v_inst_793_, lean_object* v_inst_794_, lean_object* v_inst_795_, lean_object* v_inst_796_, lean_object* v_S_797_, lean_object* v_n_798_, lean_object* v_dl_799_, lean_object* v_W_800_, lean_object* v_H_801_, lean_object* v_i_802_, lean_object* v_j_803_){
_start:
{
lean_object* v___x_804_; 
v___x_804_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg(v_inst_789_, v_inst_790_, v_inst_791_, v_inst_792_, v_inst_793_, v_inst_794_, v_inst_795_, v_inst_796_, v_S_797_, v_n_798_, v_dl_799_, v_W_800_, v_H_801_, v_i_802_, v_j_803_);
return v___x_804_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg___lam__0(lean_object* v_inst_805_, lean_object* v_inst_806_, lean_object* v_inst_807_, lean_object* v_inst_808_, lean_object* v_inst_809_, lean_object* v_inst_810_, lean_object* v_inst_811_, lean_object* v_inst_812_, lean_object* v_S_813_, lean_object* v_n_814_, lean_object* v_W_815_, lean_object* v_H_816_, lean_object* v_dl_817_, lean_object* v_i_818_, lean_object* v_p_819_){
_start:
{
lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; 
lean_inc_n(v_p_819_, 2);
lean_inc(v_H_816_);
lean_inc_ref(v_W_815_);
lean_inc_n(v_n_814_, 2);
lean_inc(v_S_813_);
lean_inc_ref_n(v_inst_812_, 2);
lean_inc(v_inst_811_);
lean_inc_n(v_inst_810_, 2);
lean_inc_n(v_inst_809_, 3);
lean_inc(v_inst_808_);
lean_inc(v_inst_807_);
lean_inc_n(v_inst_806_, 2);
lean_inc(v_inst_805_);
v___x_820_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg(v_inst_805_, v_inst_806_, v_inst_807_, v_inst_808_, v_inst_809_, v_inst_810_, v_inst_811_, v_inst_812_, v_S_813_, v_n_814_, v_W_815_, v_H_816_, v_p_819_);
v___x_821_ = lean_apply_2(v_dl_817_, v_p_819_, v___x_820_);
v___x_822_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___redArg(v_inst_805_, v_inst_806_, v_inst_807_, v_inst_808_, v_inst_809_, v_inst_810_, v_inst_811_, v_inst_812_, v_S_813_, v_n_814_, v_W_815_, v_H_816_, v_p_819_, v_i_818_);
v___x_823_ = lean_apply_2(v_inst_809_, v___x_821_, v___x_822_);
v___x_824_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___redArg(v_inst_806_, v_inst_810_, v_inst_812_, v_n_814_);
v___x_825_ = lean_apply_2(v_inst_809_, v___x_823_, v___x_824_);
return v___x_825_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg(lean_object* v_inst_826_, lean_object* v_inst_827_, lean_object* v_inst_828_, lean_object* v_inst_829_, lean_object* v_inst_830_, lean_object* v_inst_831_, lean_object* v_inst_832_, lean_object* v_inst_833_, lean_object* v_S_834_, lean_object* v_n_835_, lean_object* v_dl_836_, lean_object* v_W_837_, lean_object* v_H_838_, lean_object* v_i_839_){
_start:
{
lean_object* v___f_840_; lean_object* v___x_841_; 
lean_inc(v_S_834_);
lean_inc(v_inst_828_);
lean_inc(v_inst_826_);
v___f_840_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg___lam__0), 15, 14);
lean_closure_set(v___f_840_, 0, v_inst_826_);
lean_closure_set(v___f_840_, 1, v_inst_827_);
lean_closure_set(v___f_840_, 2, v_inst_828_);
lean_closure_set(v___f_840_, 3, v_inst_829_);
lean_closure_set(v___f_840_, 4, v_inst_830_);
lean_closure_set(v___f_840_, 5, v_inst_831_);
lean_closure_set(v___f_840_, 6, v_inst_832_);
lean_closure_set(v___f_840_, 7, v_inst_833_);
lean_closure_set(v___f_840_, 8, v_S_834_);
lean_closure_set(v___f_840_, 9, v_n_835_);
lean_closure_set(v___f_840_, 10, v_W_837_);
lean_closure_set(v___f_840_, 11, v_H_838_);
lean_closure_set(v___f_840_, 12, v_dl_836_);
lean_closure_set(v___f_840_, 13, v_i_839_);
v___x_841_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_826_, v_inst_828_, v_S_834_, v___f_840_);
return v___x_841_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv(lean_object* v_00_u03b1_842_, lean_object* v_inst_843_, lean_object* v_inst_844_, lean_object* v_inst_845_, lean_object* v_inst_846_, lean_object* v_inst_847_, lean_object* v_inst_848_, lean_object* v_inst_849_, lean_object* v_inst_850_, lean_object* v_S_851_, lean_object* v_n_852_, lean_object* v_dl_853_, lean_object* v_W_854_, lean_object* v_H_855_, lean_object* v_i_856_){
_start:
{
lean_object* v___x_857_; 
v___x_857_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg(v_inst_843_, v_inst_844_, v_inst_845_, v_inst_846_, v_inst_847_, v_inst_848_, v_inst_849_, v_inst_850_, v_S_851_, v_n_852_, v_dl_853_, v_W_854_, v_H_855_, v_i_856_);
return v___x_857_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__0(lean_object* v_W_858_, lean_object* v_inst_859_, lean_object* v_n_860_, lean_object* v_inst_861_, lean_object* v_00_u03b7_862_, lean_object* v_inst_863_, lean_object* v_inst_864_, lean_object* v_inst_865_, lean_object* v_inst_866_, lean_object* v_inst_867_, lean_object* v_inst_868_, lean_object* v_S_869_, lean_object* v_dl_870_, lean_object* v_H_871_, lean_object* v_i_872_, lean_object* v_j_873_){
_start:
{
lean_object* v_WQ_874_; lean_object* v_ofNat_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; 
v_WQ_874_ = lean_ctor_get(v_W_858_, 0);
v_ofNat_875_ = lean_ctor_get(v_inst_859_, 0);
lean_inc(v_WQ_874_);
lean_inc(v_j_873_);
lean_inc(v_i_872_);
v___x_876_ = lean_apply_2(v_WQ_874_, v_i_872_, v_j_873_);
lean_inc(v_ofNat_875_);
lean_inc(v_n_860_);
v___x_877_ = lean_apply_1(v_ofNat_875_, v_n_860_);
lean_inc_n(v_inst_861_, 2);
v___x_878_ = lean_apply_2(v_inst_861_, v_00_u03b7_862_, v___x_877_);
lean_inc(v_inst_866_);
v___x_879_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___redArg(v_inst_863_, v_inst_864_, v_inst_865_, v_inst_866_, v_inst_861_, v_inst_867_, v_inst_868_, v_inst_859_, v_S_869_, v_n_860_, v_dl_870_, v_W_858_, v_H_871_, v_i_872_, v_j_873_);
v___x_880_ = lean_apply_2(v_inst_861_, v___x_878_, v___x_879_);
v___x_881_ = lean_apply_2(v_inst_866_, v___x_876_, v___x_880_);
return v___x_881_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__1(lean_object* v_W_882_, lean_object* v_inst_883_, lean_object* v_n_884_, lean_object* v_inst_885_, lean_object* v_00_u03b7_886_, lean_object* v_inst_887_, lean_object* v_inst_888_, lean_object* v_inst_889_, lean_object* v_inst_890_, lean_object* v_inst_891_, lean_object* v_inst_892_, lean_object* v_S_893_, lean_object* v_dl_894_, lean_object* v_H_895_, lean_object* v_i_896_, lean_object* v_j_897_){
_start:
{
lean_object* v_WK_898_; lean_object* v_ofNat_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; 
v_WK_898_ = lean_ctor_get(v_W_882_, 1);
v_ofNat_899_ = lean_ctor_get(v_inst_883_, 0);
lean_inc(v_WK_898_);
lean_inc(v_j_897_);
lean_inc(v_i_896_);
v___x_900_ = lean_apply_2(v_WK_898_, v_i_896_, v_j_897_);
lean_inc(v_ofNat_899_);
lean_inc(v_n_884_);
v___x_901_ = lean_apply_1(v_ofNat_899_, v_n_884_);
lean_inc_n(v_inst_885_, 2);
v___x_902_ = lean_apply_2(v_inst_885_, v_00_u03b7_886_, v___x_901_);
lean_inc(v_inst_890_);
v___x_903_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___redArg(v_inst_887_, v_inst_888_, v_inst_889_, v_inst_890_, v_inst_885_, v_inst_891_, v_inst_892_, v_inst_883_, v_S_893_, v_n_884_, v_dl_894_, v_W_882_, v_H_895_, v_i_896_, v_j_897_);
v___x_904_ = lean_apply_2(v_inst_885_, v___x_902_, v___x_903_);
v___x_905_ = lean_apply_2(v_inst_890_, v___x_900_, v___x_904_);
return v___x_905_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__2(lean_object* v_W_906_, lean_object* v_inst_907_, lean_object* v_n_908_, lean_object* v_inst_909_, lean_object* v_00_u03b7_910_, lean_object* v_inst_911_, lean_object* v_inst_912_, lean_object* v_inst_913_, lean_object* v_inst_914_, lean_object* v_inst_915_, lean_object* v_inst_916_, lean_object* v_S_917_, lean_object* v_dl_918_, lean_object* v_H_919_, lean_object* v_i_920_, lean_object* v_j_921_){
_start:
{
lean_object* v_WV_922_; lean_object* v_ofNat_923_; lean_object* v___x_924_; lean_object* v___x_925_; lean_object* v___x_926_; lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; 
v_WV_922_ = lean_ctor_get(v_W_906_, 2);
v_ofNat_923_ = lean_ctor_get(v_inst_907_, 0);
lean_inc(v_WV_922_);
lean_inc(v_j_921_);
lean_inc(v_i_920_);
v___x_924_ = lean_apply_2(v_WV_922_, v_i_920_, v_j_921_);
lean_inc(v_ofNat_923_);
lean_inc(v_n_908_);
v___x_925_ = lean_apply_1(v_ofNat_923_, v_n_908_);
lean_inc_n(v_inst_909_, 2);
v___x_926_ = lean_apply_2(v_inst_909_, v_00_u03b7_910_, v___x_925_);
lean_inc(v_inst_914_);
v___x_927_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___redArg(v_inst_911_, v_inst_912_, v_inst_913_, v_inst_914_, v_inst_909_, v_inst_915_, v_inst_916_, v_inst_907_, v_S_917_, v_n_908_, v_dl_918_, v_W_906_, v_H_919_, v_i_920_, v_j_921_);
v___x_928_ = lean_apply_2(v_inst_909_, v___x_926_, v___x_927_);
v___x_929_ = lean_apply_2(v_inst_914_, v___x_924_, v___x_928_);
return v___x_929_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__3(lean_object* v_W_930_, lean_object* v_inst_931_, lean_object* v_n_932_, lean_object* v_inst_933_, lean_object* v_00_u03b7_934_, lean_object* v_inst_935_, lean_object* v_inst_936_, lean_object* v_inst_937_, lean_object* v_inst_938_, lean_object* v_inst_939_, lean_object* v_inst_940_, lean_object* v_S_941_, lean_object* v_dl_942_, lean_object* v_H_943_, lean_object* v_i_944_, lean_object* v_j_945_){
_start:
{
lean_object* v_WO_946_; lean_object* v_ofNat_947_; lean_object* v___x_948_; lean_object* v___x_949_; lean_object* v___x_950_; lean_object* v___x_951_; lean_object* v___x_952_; lean_object* v___x_953_; 
v_WO_946_ = lean_ctor_get(v_W_930_, 3);
v_ofNat_947_ = lean_ctor_get(v_inst_931_, 0);
lean_inc(v_WO_946_);
lean_inc(v_j_945_);
lean_inc(v_i_944_);
v___x_948_ = lean_apply_2(v_WO_946_, v_i_944_, v_j_945_);
lean_inc(v_ofNat_947_);
lean_inc(v_n_932_);
v___x_949_ = lean_apply_1(v_ofNat_947_, v_n_932_);
lean_inc_n(v_inst_933_, 2);
v___x_950_ = lean_apply_2(v_inst_933_, v_00_u03b7_934_, v___x_949_);
lean_inc(v_inst_938_);
v___x_951_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___redArg(v_inst_935_, v_inst_936_, v_inst_937_, v_inst_938_, v_inst_933_, v_inst_939_, v_inst_940_, v_inst_931_, v_S_941_, v_n_932_, v_dl_942_, v_W_930_, v_H_943_, v_i_944_, v_j_945_);
v___x_952_ = lean_apply_2(v_inst_933_, v___x_950_, v___x_951_);
v___x_953_ = lean_apply_2(v_inst_938_, v___x_948_, v___x_952_);
return v___x_953_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__4(lean_object* v_W_954_, lean_object* v_inst_955_, lean_object* v_n_956_, lean_object* v_inst_957_, lean_object* v_00_u03b7_958_, lean_object* v_inst_959_, lean_object* v_inst_960_, lean_object* v_inst_961_, lean_object* v_inst_962_, lean_object* v_inst_963_, lean_object* v_inst_964_, lean_object* v_S_965_, lean_object* v_dl_966_, lean_object* v_H_967_, lean_object* v_i_968_){
_start:
{
lean_object* v_v_969_; lean_object* v_ofNat_970_; lean_object* v___x_971_; lean_object* v___x_972_; lean_object* v___x_973_; lean_object* v___x_974_; lean_object* v___x_975_; lean_object* v___x_976_; 
v_v_969_ = lean_ctor_get(v_W_954_, 4);
v_ofNat_970_ = lean_ctor_get(v_inst_955_, 0);
lean_inc(v_v_969_);
lean_inc(v_i_968_);
v___x_971_ = lean_apply_1(v_v_969_, v_i_968_);
lean_inc(v_ofNat_970_);
lean_inc(v_n_956_);
v___x_972_ = lean_apply_1(v_ofNat_970_, v_n_956_);
lean_inc_n(v_inst_957_, 2);
v___x_973_ = lean_apply_2(v_inst_957_, v_00_u03b7_958_, v___x_972_);
lean_inc(v_inst_962_);
v___x_974_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___redArg(v_inst_959_, v_inst_960_, v_inst_961_, v_inst_962_, v_inst_957_, v_inst_963_, v_inst_964_, v_inst_955_, v_S_965_, v_n_956_, v_dl_966_, v_W_954_, v_H_967_, v_i_968_);
v___x_975_ = lean_apply_2(v_inst_957_, v___x_973_, v___x_974_);
v___x_976_ = lean_apply_2(v_inst_962_, v___x_971_, v___x_975_);
return v___x_976_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg(lean_object* v_inst_977_, lean_object* v_inst_978_, lean_object* v_inst_979_, lean_object* v_inst_980_, lean_object* v_inst_981_, lean_object* v_inst_982_, lean_object* v_inst_983_, lean_object* v_inst_984_, lean_object* v_S_985_, lean_object* v_n_986_, lean_object* v_dl_987_, lean_object* v_00_u03b7_988_, lean_object* v_W_989_, lean_object* v_H_990_){
_start:
{
lean_object* v___f_991_; lean_object* v___f_992_; lean_object* v___f_993_; lean_object* v___f_994_; lean_object* v___f_995_; lean_object* v___x_996_; 
lean_inc_n(v_H_990_, 4);
lean_inc_n(v_dl_987_, 4);
lean_inc_n(v_S_985_, 4);
lean_inc_n(v_inst_983_, 4);
lean_inc_n(v_inst_982_, 4);
lean_inc_n(v_inst_980_, 4);
lean_inc_n(v_inst_979_, 4);
lean_inc_n(v_inst_978_, 4);
lean_inc_n(v_inst_977_, 4);
lean_inc_n(v_00_u03b7_988_, 4);
lean_inc_n(v_inst_981_, 4);
lean_inc_n(v_n_986_, 4);
lean_inc_ref_n(v_inst_984_, 4);
lean_inc_ref_n(v_W_989_, 4);
v___f_991_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__0), 16, 14);
lean_closure_set(v___f_991_, 0, v_W_989_);
lean_closure_set(v___f_991_, 1, v_inst_984_);
lean_closure_set(v___f_991_, 2, v_n_986_);
lean_closure_set(v___f_991_, 3, v_inst_981_);
lean_closure_set(v___f_991_, 4, v_00_u03b7_988_);
lean_closure_set(v___f_991_, 5, v_inst_977_);
lean_closure_set(v___f_991_, 6, v_inst_978_);
lean_closure_set(v___f_991_, 7, v_inst_979_);
lean_closure_set(v___f_991_, 8, v_inst_980_);
lean_closure_set(v___f_991_, 9, v_inst_982_);
lean_closure_set(v___f_991_, 10, v_inst_983_);
lean_closure_set(v___f_991_, 11, v_S_985_);
lean_closure_set(v___f_991_, 12, v_dl_987_);
lean_closure_set(v___f_991_, 13, v_H_990_);
v___f_992_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__1), 16, 14);
lean_closure_set(v___f_992_, 0, v_W_989_);
lean_closure_set(v___f_992_, 1, v_inst_984_);
lean_closure_set(v___f_992_, 2, v_n_986_);
lean_closure_set(v___f_992_, 3, v_inst_981_);
lean_closure_set(v___f_992_, 4, v_00_u03b7_988_);
lean_closure_set(v___f_992_, 5, v_inst_977_);
lean_closure_set(v___f_992_, 6, v_inst_978_);
lean_closure_set(v___f_992_, 7, v_inst_979_);
lean_closure_set(v___f_992_, 8, v_inst_980_);
lean_closure_set(v___f_992_, 9, v_inst_982_);
lean_closure_set(v___f_992_, 10, v_inst_983_);
lean_closure_set(v___f_992_, 11, v_S_985_);
lean_closure_set(v___f_992_, 12, v_dl_987_);
lean_closure_set(v___f_992_, 13, v_H_990_);
v___f_993_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__2), 16, 14);
lean_closure_set(v___f_993_, 0, v_W_989_);
lean_closure_set(v___f_993_, 1, v_inst_984_);
lean_closure_set(v___f_993_, 2, v_n_986_);
lean_closure_set(v___f_993_, 3, v_inst_981_);
lean_closure_set(v___f_993_, 4, v_00_u03b7_988_);
lean_closure_set(v___f_993_, 5, v_inst_977_);
lean_closure_set(v___f_993_, 6, v_inst_978_);
lean_closure_set(v___f_993_, 7, v_inst_979_);
lean_closure_set(v___f_993_, 8, v_inst_980_);
lean_closure_set(v___f_993_, 9, v_inst_982_);
lean_closure_set(v___f_993_, 10, v_inst_983_);
lean_closure_set(v___f_993_, 11, v_S_985_);
lean_closure_set(v___f_993_, 12, v_dl_987_);
lean_closure_set(v___f_993_, 13, v_H_990_);
v___f_994_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__3), 16, 14);
lean_closure_set(v___f_994_, 0, v_W_989_);
lean_closure_set(v___f_994_, 1, v_inst_984_);
lean_closure_set(v___f_994_, 2, v_n_986_);
lean_closure_set(v___f_994_, 3, v_inst_981_);
lean_closure_set(v___f_994_, 4, v_00_u03b7_988_);
lean_closure_set(v___f_994_, 5, v_inst_977_);
lean_closure_set(v___f_994_, 6, v_inst_978_);
lean_closure_set(v___f_994_, 7, v_inst_979_);
lean_closure_set(v___f_994_, 8, v_inst_980_);
lean_closure_set(v___f_994_, 9, v_inst_982_);
lean_closure_set(v___f_994_, 10, v_inst_983_);
lean_closure_set(v___f_994_, 11, v_S_985_);
lean_closure_set(v___f_994_, 12, v_dl_987_);
lean_closure_set(v___f_994_, 13, v_H_990_);
v___f_995_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg___lam__4), 15, 14);
lean_closure_set(v___f_995_, 0, v_W_989_);
lean_closure_set(v___f_995_, 1, v_inst_984_);
lean_closure_set(v___f_995_, 2, v_n_986_);
lean_closure_set(v___f_995_, 3, v_inst_981_);
lean_closure_set(v___f_995_, 4, v_00_u03b7_988_);
lean_closure_set(v___f_995_, 5, v_inst_977_);
lean_closure_set(v___f_995_, 6, v_inst_978_);
lean_closure_set(v___f_995_, 7, v_inst_979_);
lean_closure_set(v___f_995_, 8, v_inst_980_);
lean_closure_set(v___f_995_, 9, v_inst_982_);
lean_closure_set(v___f_995_, 10, v_inst_983_);
lean_closure_set(v___f_995_, 11, v_S_985_);
lean_closure_set(v___f_995_, 12, v_dl_987_);
lean_closure_set(v___f_995_, 13, v_H_990_);
v___x_996_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_996_, 0, v___f_991_);
lean_ctor_set(v___x_996_, 1, v___f_992_);
lean_ctor_set(v___x_996_, 2, v___f_993_);
lean_ctor_set(v___x_996_, 3, v___f_994_);
lean_ctor_set(v___x_996_, 4, v___f_995_);
return v___x_996_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep(lean_object* v_00_u03b1_997_, lean_object* v_inst_998_, lean_object* v_inst_999_, lean_object* v_inst_1000_, lean_object* v_inst_1001_, lean_object* v_inst_1002_, lean_object* v_inst_1003_, lean_object* v_inst_1004_, lean_object* v_inst_1005_, lean_object* v_S_1006_, lean_object* v_n_1007_, lean_object* v_dl_1008_, lean_object* v_00_u03b7_1009_, lean_object* v_W_1010_, lean_object* v_H_1011_){
_start:
{
lean_object* v___x_1012_; 
v___x_1012_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___redArg(v_inst_998_, v_inst_999_, v_inst_1000_, v_inst_1001_, v_inst_1002_, v_inst_1003_, v_inst_1004_, v_inst_1005_, v_S_1006_, v_n_1007_, v_dl_1008_, v_00_u03b7_1009_, v_W_1010_, v_H_1011_);
return v___x_1012_;
}
}
LEAN_EXPORT double lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF(lean_object* v_s_1013_){
_start:
{
lean_object* v___x_1014_; lean_object* v___x_1015_; lean_object* v___x_1016_; lean_object* v___x_1017_; uint64_t v___x_1018_; double v___x_1019_; 
v___x_1014_ = lean_unsigned_to_nat(0u);
v___x_1015_ = lean_string_utf8_byte_size(v_s_1013_);
v___x_1016_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1016_, 0, v_s_1013_);
lean_ctor_set(v___x_1016_, 1, v___x_1014_);
lean_ctor_set(v___x_1016_, 2, v___x_1015_);
v___x_1017_ = l_String_Slice_toNat_x21(v___x_1016_);
lean_dec_ref_known(v___x_1016_, 3);
v___x_1018_ = lean_uint64_of_nat(v___x_1017_);
lean_dec(v___x_1017_);
v___x_1019_ = lean_float_of_bits(v___x_1018_);
return v___x_1019_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF___boxed(lean_object* v_s_1020_){
_start:
{
double v_res_1021_; lean_object* v_r_1022_; 
v_res_1021_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF(v_s_1020_);
v_r_1022_ = lean_box_float(v_res_1021_);
return v_r_1022_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(double v_x_1023_){
_start:
{
uint64_t v___x_1024_; lean_object* v___x_1025_; lean_object* v___x_1026_; 
v___x_1024_ = lean_float_to_bits(v_x_1023_);
v___x_1025_ = lean_uint64_to_nat(v___x_1024_);
v___x_1026_ = l_Nat_reprFast(v___x_1025_);
return v___x_1026_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF___boxed(lean_object* v_x_1027_){
_start:
{
double v_x_boxed_1028_; lean_object* v_res_1029_; 
v_x_boxed_1028_ = lean_unbox_float(v_x_1027_);
lean_dec_ref(v_x_1027_);
v_res_1029_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(v_x_boxed_1028_);
return v_res_1029_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0(lean_object* v_n_1030_, double v___x_1031_, lean_object* v_a_1032_, lean_object* v_i_1033_, lean_object* v_j_1034_){
_start:
{
lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; double v___x_1039_; 
v___x_1035_ = lean_nat_mul(v_i_1033_, v_n_1030_);
v___x_1036_ = lean_nat_add(v___x_1035_, v_j_1034_);
lean_dec(v___x_1035_);
v___x_1037_ = lean_box_float(v___x_1031_);
v___x_1038_ = lean_array_get(v___x_1037_, v_a_1032_, v___x_1036_);
lean_dec(v___x_1036_);
lean_dec(v___x_1037_);
v___x_1039_ = lean_unbox_float(v___x_1038_);
lean_dec(v___x_1038_);
return v___x_1039_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed(lean_object* v_n_1040_, lean_object* v___x_1041_, lean_object* v_a_1042_, lean_object* v_i_1043_, lean_object* v_j_1044_){
_start:
{
double v___x_5642__boxed_1045_; double v_res_1046_; lean_object* v_r_1047_; 
v___x_5642__boxed_1045_ = lean_unbox_float(v___x_1041_);
lean_dec_ref(v___x_1041_);
v_res_1046_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0(v_n_1040_, v___x_5642__boxed_1045_, v_a_1042_, v_i_1043_, v_j_1044_);
lean_dec(v_j_1044_);
lean_dec(v_i_1043_);
lean_dec_ref(v_a_1042_);
lean_dec(v_n_1040_);
v_r_1047_ = lean_box_float(v_res_1046_);
return v_r_1047_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1(double v___x_1048_, lean_object* v_v_1049_, lean_object* v_i_1050_){
_start:
{
lean_object* v___x_1051_; lean_object* v___x_1052_; double v___x_1053_; 
v___x_1051_ = lean_box_float(v___x_1048_);
v___x_1052_ = lean_array_get(v___x_1051_, v_v_1049_, v_i_1050_);
lean_dec(v___x_1051_);
v___x_1053_ = lean_unbox_float(v___x_1052_);
lean_dec(v___x_1052_);
return v___x_1053_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1___boxed(lean_object* v___x_1054_, lean_object* v_v_1055_, lean_object* v_i_1056_){
_start:
{
double v___x_5655__boxed_1057_; double v_res_1058_; lean_object* v_r_1059_; 
v___x_5655__boxed_1057_ = lean_unbox_float(v___x_1054_);
lean_dec_ref(v___x_1054_);
v_res_1058_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1(v___x_5655__boxed_1057_, v_v_1055_, v_i_1056_);
lean_dec(v_i_1056_);
lean_dec_ref(v_v_1055_);
v_r_1059_ = lean_box_float(v_res_1058_);
return v_r_1059_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1(double v___x_1060_, lean_object* v_y_1061_, lean_object* v_p_1062_, double v_f_1063_){
_start:
{
lean_object* v___x_1064_; lean_object* v___x_1065_; double v___x_1066_; double v___x_1067_; 
v___x_1064_ = lean_box_float(v___x_1060_);
v___x_1065_ = lean_array_get(v___x_1064_, v_y_1061_, v_p_1062_);
lean_dec(v___x_1064_);
v___x_1066_ = lean_unbox_float(v___x_1065_);
lean_dec(v___x_1065_);
v___x_1067_ = lean_float_sub(v_f_1063_, v___x_1066_);
return v___x_1067_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1___boxed(lean_object* v___x_1068_, lean_object* v_y_1069_, lean_object* v_p_1070_, lean_object* v_f_1071_){
_start:
{
double v___x_5664__boxed_1072_; double v_f_boxed_1073_; double v_res_1074_; lean_object* v_r_1075_; 
v___x_5664__boxed_1072_ = lean_unbox_float(v___x_1068_);
lean_dec_ref(v___x_1068_);
v_f_boxed_1073_ = lean_unbox_float(v_f_1071_);
lean_dec_ref(v_f_1071_);
v_res_1074_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1(v___x_5664__boxed_1072_, v_y_1069_, v_p_1070_, v_f_boxed_1073_);
lean_dec(v_p_1070_);
lean_dec_ref(v_y_1069_);
v_r_1075_ = lean_box_float(v_res_1074_);
return v_r_1075_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0(lean_object* v_n_1076_, double v___x_1077_, lean_object* v_H_1078_, lean_object* v_p_1079_, lean_object* v_j_1080_){
_start:
{
lean_object* v___x_1081_; lean_object* v___x_1082_; lean_object* v___x_1083_; lean_object* v___x_1084_; double v___x_1085_; 
v___x_1081_ = lean_nat_mul(v_p_1079_, v_n_1076_);
v___x_1082_ = lean_nat_add(v___x_1081_, v_j_1080_);
lean_dec(v___x_1081_);
v___x_1083_ = lean_box_float(v___x_1077_);
v___x_1084_ = lean_array_get(v___x_1083_, v_H_1078_, v___x_1082_);
lean_dec(v___x_1082_);
lean_dec(v___x_1083_);
v___x_1085_ = lean_unbox_float(v___x_1084_);
lean_dec(v___x_1084_);
return v___x_1085_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed(lean_object* v_n_1086_, lean_object* v___x_1087_, lean_object* v_H_1088_, lean_object* v_p_1089_, lean_object* v_j_1090_){
_start:
{
double v___x_5675__boxed_1091_; double v_res_1092_; lean_object* v_r_1093_; 
v___x_5675__boxed_1091_ = lean_unbox_float(v___x_1087_);
lean_dec_ref(v___x_1087_);
v_res_1092_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0(v_n_1086_, v___x_5675__boxed_1091_, v_H_1088_, v_p_1089_, v_j_1090_);
lean_dec(v_j_1090_);
lean_dec(v_p_1089_);
lean_dec_ref(v_H_1088_);
lean_dec(v_n_1086_);
v_r_1093_ = lean_box_float(v_res_1092_);
return v_r_1093_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0(lean_object* v_w_1094_, lean_object* v_x_1095_, lean_object* v_j_1096_){
_start:
{
lean_object* v___x_1097_; lean_object* v___x_1098_; double v___x_1099_; double v___x_1100_; double v___x_1101_; 
lean_inc(v_j_1096_);
v___x_1097_ = lean_apply_1(v_w_1094_, v_j_1096_);
v___x_1098_ = lean_apply_1(v_x_1095_, v_j_1096_);
v___x_1099_ = lean_unbox_float(v___x_1097_);
lean_dec_ref(v___x_1097_);
v___x_1100_ = lean_unbox_float(v___x_1098_);
lean_dec_ref(v___x_1098_);
v___x_1101_ = lean_float_mul(v___x_1099_, v___x_1100_);
return v___x_1101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0___boxed(lean_object* v_w_1102_, lean_object* v_x_1103_, lean_object* v_j_1104_){
_start:
{
double v_res_1105_; lean_object* v_r_1106_; 
v_res_1105_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0(v_w_1102_, v_x_1103_, v_j_1104_);
v_r_1106_ = lean_box_float(v_res_1105_);
return v_r_1106_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28(lean_object* v_f_1107_, double v_x_1108_, lean_object* v_x_1109_){
_start:
{
if (lean_obj_tag(v_x_1109_) == 0)
{
lean_dec_ref(v_f_1107_);
return v_x_1108_;
}
else
{
lean_object* v_head_1110_; lean_object* v_tail_1111_; lean_object* v___x_1112_; double v___x_1113_; double v___x_1114_; 
v_head_1110_ = lean_ctor_get(v_x_1109_, 0);
lean_inc(v_head_1110_);
v_tail_1111_ = lean_ctor_get(v_x_1109_, 1);
lean_inc(v_tail_1111_);
lean_dec_ref_known(v_x_1109_, 2);
lean_inc_ref(v_f_1107_);
v___x_1112_ = lean_apply_1(v_f_1107_, v_head_1110_);
v___x_1113_ = lean_unbox_float(v___x_1112_);
lean_dec_ref(v___x_1112_);
v___x_1114_ = lean_float_add(v_x_1108_, v___x_1113_);
v_x_1108_ = v___x_1114_;
v_x_1109_ = v_tail_1111_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28___boxed(lean_object* v_f_1116_, lean_object* v_x_1117_, lean_object* v_x_1118_){
_start:
{
double v_x_5698__boxed_1119_; double v_res_1120_; lean_object* v_r_1121_; 
v_x_5698__boxed_1119_ = lean_unbox_float(v_x_1117_);
lean_dec_ref(v_x_1117_);
v_res_1120_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28(v_f_1116_, v_x_5698__boxed_1119_, v_x_1118_);
v_r_1121_ = lean_box_float(v_res_1120_);
return v_r_1121_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0(void){
_start:
{
lean_object* v___x_1122_; double v___x_1123_; 
v___x_1122_ = lean_unsigned_to_nat(0u);
v___x_1123_ = lean_float_of_nat(v___x_1122_);
return v___x_1123_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(lean_object* v_n_1124_, lean_object* v_f_1125_){
_start:
{
double v___x_1126_; lean_object* v___x_1127_; double v___x_1128_; 
v___x_1126_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0);
v___x_1127_ = l_List_finRange(v_n_1124_);
v___x_1128_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14_spec__28(v_f_1125_, v___x_1126_, v___x_1127_);
return v___x_1128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___boxed(lean_object* v_n_1129_, lean_object* v_f_1130_){
_start:
{
double v_res_1131_; lean_object* v_r_1132_; 
v_res_1131_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_n_1129_, v_f_1130_);
v_r_1132_ = lean_box_float(v_res_1131_);
return v_r_1132_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7(lean_object* v_n_1133_, lean_object* v_w_1134_, lean_object* v_x_1135_){
_start:
{
lean_object* v___f_1136_; double v___x_1137_; 
v___f_1136_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___lam__0___boxed), 3, 2);
lean_closure_set(v___f_1136_, 0, v_w_1134_);
lean_closure_set(v___f_1136_, 1, v_x_1135_);
v___x_1137_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_n_1133_, v___f_1136_);
return v___x_1137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___boxed(lean_object* v_n_1138_, lean_object* v_w_1139_, lean_object* v_x_1140_){
_start:
{
double v_res_1141_; lean_object* v_r_1142_; 
v_res_1141_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7(v_n_1138_, v_w_1139_, v_x_1140_);
v_r_1142_ = lean_box_float(v_res_1141_);
return v_r_1142_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(lean_object* v_n_1143_, double v_factor_1144_, lean_object* v_w_1145_, lean_object* v_x_1146_, lean_object* v_i_1147_){
_start:
{
lean_object* v___x_1148_; double v___x_1149_; double v___x_1150_; 
v___x_1148_ = lean_apply_1(v_w_1145_, v_i_1147_);
v___x_1149_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7(v_n_1143_, v___x_1148_, v_x_1146_);
v___x_1150_ = lean_float_mul(v___x_1149_, v_factor_1144_);
return v___x_1150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg___boxed(lean_object* v_n_1151_, lean_object* v_factor_1152_, lean_object* v_w_1153_, lean_object* v_x_1154_, lean_object* v_i_1155_){
_start:
{
double v_factor_boxed_1156_; double v_res_1157_; lean_object* v_r_1158_; 
v_factor_boxed_1156_ = lean_unbox_float(v_factor_1152_);
lean_dec_ref(v_factor_1152_);
v_res_1157_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1151_, v_factor_boxed_1156_, v_w_1153_, v_x_1154_, v_i_1155_);
v_r_1158_ = lean_box_float(v_res_1157_);
return v_r_1158_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0(void){
_start:
{
lean_object* v___x_1159_; double v___x_1160_; 
v___x_1159_ = lean_unsigned_to_nat(1u);
v___x_1160_ = lean_float_of_nat(v___x_1159_);
return v___x_1160_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(lean_object* v_n_1161_){
_start:
{
double v___x_1162_; double v___x_1163_; double v___x_1164_; double v___x_1165_; 
v___x_1162_ = lean_float_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0);
v___x_1163_ = lean_float_of_nat(v_n_1161_);
v___x_1164_ = sqrt(v___x_1163_);
v___x_1165_ = lean_float_div(v___x_1162_, v___x_1164_);
return v___x_1165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___boxed(lean_object* v_n_1166_){
_start:
{
double v_res_1167_; lean_object* v_r_1168_; 
v_res_1167_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1166_);
v_r_1168_ = lean_box_float(v_res_1167_);
return v_r_1168_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg(lean_object* v_n_1169_, lean_object* v_W_1170_, lean_object* v_H_1171_, lean_object* v_p_1172_, lean_object* v_a_1173_){
_start:
{
lean_object* v_WK_1174_; double v___x_1175_; lean_object* v___x_1176_; double v___x_1177_; 
v_WK_1174_ = lean_ctor_get(v_W_1170_, 1);
lean_inc(v_WK_1174_);
lean_dec_ref(v_W_1170_);
lean_inc(v_n_1169_);
v___x_1175_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1169_);
v___x_1176_ = lean_apply_1(v_H_1171_, v_p_1172_);
v___x_1177_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1169_, v___x_1175_, v_WK_1174_, v___x_1176_, v_a_1173_);
return v___x_1177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg___boxed(lean_object* v_n_1178_, lean_object* v_W_1179_, lean_object* v_H_1180_, lean_object* v_p_1181_, lean_object* v_a_1182_){
_start:
{
double v_res_1183_; lean_object* v_r_1184_; 
v_res_1183_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg(v_n_1178_, v_W_1179_, v_H_1180_, v_p_1181_, v_a_1182_);
v_r_1184_ = lean_box_float(v_res_1183_);
return v_r_1184_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1(lean_object* v_n_1185_, lean_object* v_W_1186_, lean_object* v_H_1187_, lean_object* v___y_1188_, lean_object* v___y_1189_){
_start:
{
double v___x_1190_; 
v___x_1190_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg(v_n_1185_, v_W_1186_, v_H_1187_, v___y_1188_, v___y_1189_);
return v___x_1190_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1___boxed(lean_object* v_n_1191_, lean_object* v_W_1192_, lean_object* v_H_1193_, lean_object* v___y_1194_, lean_object* v___y_1195_){
_start:
{
double v_res_1196_; lean_object* v_r_1197_; 
v_res_1196_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1(v_n_1191_, v_W_1192_, v_H_1193_, v___y_1194_, v___y_1195_);
v_r_1197_ = lean_box_float(v_res_1196_);
return v_r_1197_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg(lean_object* v_n_1198_, lean_object* v_W_1199_, lean_object* v_H_1200_, lean_object* v_p_1201_, lean_object* v_a_1202_){
_start:
{
lean_object* v_WQ_1203_; double v___x_1204_; lean_object* v___x_1205_; double v___x_1206_; 
v_WQ_1203_ = lean_ctor_get(v_W_1199_, 0);
lean_inc(v_WQ_1203_);
lean_dec_ref(v_W_1199_);
lean_inc(v_n_1198_);
v___x_1204_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1198_);
v___x_1205_ = lean_apply_1(v_H_1200_, v_p_1201_);
v___x_1206_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1198_, v___x_1204_, v_WQ_1203_, v___x_1205_, v_a_1202_);
return v___x_1206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg___boxed(lean_object* v_n_1207_, lean_object* v_W_1208_, lean_object* v_H_1209_, lean_object* v_p_1210_, lean_object* v_a_1211_){
_start:
{
double v_res_1212_; lean_object* v_r_1213_; 
v_res_1212_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg(v_n_1207_, v_W_1208_, v_H_1209_, v_p_1210_, v_a_1211_);
v_r_1213_ = lean_box_float(v_res_1212_);
return v_r_1213_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0(lean_object* v_n_1214_, lean_object* v_W_1215_, lean_object* v_H_1216_, lean_object* v___y_1217_, lean_object* v___y_1218_){
_start:
{
double v___x_1219_; 
v___x_1219_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg(v_n_1214_, v_W_1215_, v_H_1216_, v___y_1217_, v___y_1218_);
return v___x_1219_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0___boxed(lean_object* v_n_1220_, lean_object* v_W_1221_, lean_object* v_H_1222_, lean_object* v___y_1223_, lean_object* v___y_1224_){
_start:
{
double v_res_1225_; lean_object* v_r_1226_; 
v_res_1225_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0(v_n_1220_, v_W_1221_, v_H_1222_, v___y_1223_, v___y_1224_);
v_r_1226_ = lean_box_float(v_res_1225_);
return v_r_1226_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0(lean_object* v_w_1227_, lean_object* v___x_1228_, lean_object* v_j_1229_){
_start:
{
lean_object* v___x_1230_; lean_object* v___x_1231_; double v___x_1232_; double v___x_1233_; double v___x_1234_; 
lean_inc(v_j_1229_);
v___x_1230_ = lean_apply_1(v_w_1227_, v_j_1229_);
v___x_1231_ = lean_apply_1(v___x_1228_, v_j_1229_);
v___x_1232_ = lean_unbox_float(v___x_1230_);
lean_dec_ref(v___x_1230_);
v___x_1233_ = lean_unbox_float(v___x_1231_);
lean_dec_ref(v___x_1231_);
v___x_1234_ = lean_float_mul(v___x_1232_, v___x_1233_);
return v___x_1234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0___boxed(lean_object* v_w_1235_, lean_object* v___x_1236_, lean_object* v_j_1237_){
_start:
{
double v_res_1238_; lean_object* v_r_1239_; 
v_res_1238_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0(v_w_1235_, v___x_1236_, v_j_1237_);
v_r_1239_ = lean_box_float(v_res_1238_);
return v_r_1239_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36(lean_object* v___x_1240_, lean_object* v_n_1241_, lean_object* v_w_1242_){
_start:
{
lean_object* v___f_1243_; double v___x_1244_; 
v___f_1243_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___lam__0___boxed), 3, 2);
lean_closure_set(v___f_1243_, 0, v_w_1242_);
lean_closure_set(v___f_1243_, 1, v___x_1240_);
v___x_1244_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_n_1241_, v___f_1243_);
return v___x_1244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36___boxed(lean_object* v___x_1245_, lean_object* v_n_1246_, lean_object* v_w_1247_){
_start:
{
double v_res_1248_; lean_object* v_r_1249_; 
v_res_1248_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36(v___x_1245_, v_n_1246_, v_w_1247_);
v_r_1249_ = lean_box_float(v_res_1248_);
return v_r_1249_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg(lean_object* v_d_1250_, double v_factor_1251_, lean_object* v_a_1252_, lean_object* v_b_1253_, lean_object* v_q_1254_, lean_object* v_k_1255_){
_start:
{
lean_object* v___x_1256_; lean_object* v___x_1257_; double v___x_1258_; double v___x_1259_; 
v___x_1256_ = lean_apply_1(v_a_1252_, v_q_1254_);
v___x_1257_ = lean_apply_1(v_b_1253_, v_k_1255_);
v___x_1258_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16_spec__36(v___x_1257_, v_d_1250_, v___x_1256_);
v___x_1259_ = lean_float_mul(v___x_1258_, v_factor_1251_);
return v___x_1259_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg___boxed(lean_object* v_d_1260_, lean_object* v_factor_1261_, lean_object* v_a_1262_, lean_object* v_b_1263_, lean_object* v_q_1264_, lean_object* v_k_1265_){
_start:
{
double v_factor_boxed_1266_; double v_res_1267_; lean_object* v_r_1268_; 
v_factor_boxed_1266_ = lean_unbox_float(v_factor_1261_);
lean_dec_ref(v_factor_1261_);
v_res_1267_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg(v_d_1260_, v_factor_boxed_1266_, v_a_1262_, v_b_1263_, v_q_1264_, v_k_1265_);
v_r_1268_ = lean_box_float(v_res_1267_);
return v_r_1268_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(lean_object* v_n_1269_){
_start:
{
double v___x_1270_; double v___x_1271_; double v___x_1272_; 
v___x_1270_ = lean_float_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4___closed__0);
v___x_1271_ = lean_float_of_nat(v_n_1269_);
v___x_1272_ = lean_float_div(v___x_1270_, v___x_1271_);
return v___x_1272_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2___boxed(lean_object* v_n_1273_){
_start:
{
double v_res_1274_; lean_object* v_r_1275_; 
v_res_1274_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_1273_);
v_r_1275_ = lean_box_float(v_res_1274_);
return v_r_1275_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7(lean_object* v_S_1276_, lean_object* v_n_1277_, lean_object* v_W_1278_, lean_object* v_H_1279_, lean_object* v_a_1280_, lean_object* v_a_1281_){
_start:
{
lean_object* v___f_1282_; lean_object* v___f_1283_; double v___x_1284_; double v___x_1285_; 
lean_inc_ref(v_H_1279_);
lean_inc_ref(v_W_1278_);
lean_inc_n(v_n_1277_, 3);
v___f_1282_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0___boxed), 5, 3);
lean_closure_set(v___f_1282_, 0, v_n_1277_);
lean_closure_set(v___f_1282_, 1, v_W_1278_);
lean_closure_set(v___f_1282_, 2, v_H_1279_);
v___f_1283_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1___boxed), 5, 3);
lean_closure_set(v___f_1283_, 0, v_n_1277_);
lean_closure_set(v___f_1283_, 1, v_W_1278_);
lean_closure_set(v___f_1283_, 2, v_H_1279_);
v___x_1284_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_1277_);
v___x_1285_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg(v_n_1277_, v___x_1284_, v___f_1282_, v___f_1283_, v_a_1280_, v_a_1281_);
return v___x_1285_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___boxed(lean_object* v_S_1286_, lean_object* v_n_1287_, lean_object* v_W_1288_, lean_object* v_H_1289_, lean_object* v_a_1290_, lean_object* v_a_1291_){
_start:
{
double v_res_1292_; lean_object* v_r_1293_; 
v_res_1292_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7(v_S_1286_, v_n_1287_, v_W_1288_, v_H_1289_, v_a_1290_, v_a_1291_);
lean_dec(v_S_1286_);
v_r_1293_ = lean_box_float(v_res_1292_);
return v_r_1293_;
}
}
static lean_object* _init_lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1(void){
_start:
{
double v___x_1294_; lean_object* v___x_1295_; 
v___x_1294_ = l_instInhabitedFloat;
v___x_1295_ = lean_box_float(v___x_1294_);
return v___x_1295_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg(lean_object* v_S_1296_, lean_object* v_n_1297_, lean_object* v___x_1298_, lean_object* v_H_1299_, lean_object* v_a_1300_, lean_object* v_as_x27_1301_, lean_object* v_b_1302_){
_start:
{
if (lean_obj_tag(v_as_x27_1301_) == 0)
{
lean_dec(v_a_1300_);
lean_dec_ref(v_H_1299_);
lean_dec_ref(v___x_1298_);
lean_dec(v_n_1297_);
return v_b_1302_;
}
else
{
lean_object* v_head_1303_; lean_object* v_tail_1304_; lean_object* v___x_1305_; lean_object* v_tok_1306_; double v___x_1307_; lean_object* v___x_1308_; lean_object* v___x_1309_; 
v_head_1303_ = lean_ctor_get(v_as_x27_1301_, 0);
v_tail_1304_ = lean_ctor_get(v_as_x27_1301_, 1);
v___x_1305_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_1299_);
lean_inc_n(v_n_1297_, 2);
v_tok_1306_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_1306_, 0, v_n_1297_);
lean_closure_set(v_tok_1306_, 1, v___x_1305_);
lean_closure_set(v_tok_1306_, 2, v_H_1299_);
lean_inc(v_head_1303_);
lean_inc(v_a_1300_);
lean_inc_ref(v___x_1298_);
v___x_1307_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7(v_S_1296_, v_n_1297_, v___x_1298_, v_tok_1306_, v_a_1300_, v_head_1303_);
v___x_1308_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(v___x_1307_);
v___x_1309_ = lean_array_push(v_b_1302_, v___x_1308_);
v_as_x27_1301_ = v_tail_1304_;
v_b_1302_ = v___x_1309_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed(lean_object* v_S_1311_, lean_object* v_n_1312_, lean_object* v___x_1313_, lean_object* v_H_1314_, lean_object* v_a_1315_, lean_object* v_as_x27_1316_, lean_object* v_b_1317_){
_start:
{
lean_object* v_res_1318_; 
v_res_1318_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg(v_S_1311_, v_n_1312_, v___x_1313_, v_H_1314_, v_a_1315_, v_as_x27_1316_, v_b_1317_);
lean_dec(v_as_x27_1316_);
lean_dec(v_S_1311_);
return v_res_1318_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(lean_object* v_S_1319_, lean_object* v_n_1320_, lean_object* v___x_1321_, lean_object* v_H_1322_, lean_object* v___x_1323_, lean_object* v_as_x27_1324_, lean_object* v_b_1325_){
_start:
{
if (lean_obj_tag(v_as_x27_1324_) == 0)
{
lean_dec_ref(v_H_1322_);
lean_dec_ref(v___x_1321_);
lean_dec(v_n_1320_);
return v_b_1325_;
}
else
{
lean_object* v_head_1326_; lean_object* v_tail_1327_; lean_object* v___x_1328_; 
v_head_1326_ = lean_ctor_get(v_as_x27_1324_, 0);
v_tail_1327_ = lean_ctor_get(v_as_x27_1324_, 1);
lean_inc(v_head_1326_);
lean_inc_ref(v_H_1322_);
lean_inc_ref(v___x_1321_);
lean_inc(v_n_1320_);
v___x_1328_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg(v_S_1319_, v_n_1320_, v___x_1321_, v_H_1322_, v_head_1326_, v___x_1323_, v_b_1325_);
v_as_x27_1324_ = v_tail_1327_;
v_b_1325_ = v___x_1328_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg___boxed(lean_object* v_S_1330_, lean_object* v_n_1331_, lean_object* v___x_1332_, lean_object* v_H_1333_, lean_object* v___x_1334_, lean_object* v_as_x27_1335_, lean_object* v_b_1336_){
_start:
{
lean_object* v_res_1337_; 
v_res_1337_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(v_S_1330_, v_n_1331_, v___x_1332_, v_H_1333_, v___x_1334_, v_as_x27_1335_, v_b_1336_);
lean_dec(v_as_x27_1335_);
lean_dec(v___x_1334_);
lean_dec(v_S_1330_);
return v_res_1337_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg(lean_object* v_n_1338_, lean_object* v_W_1339_, lean_object* v_H_1340_, lean_object* v_p_1341_, lean_object* v_a_1342_){
_start:
{
lean_object* v_WV_1343_; double v___x_1344_; lean_object* v___x_1345_; double v___x_1346_; 
v_WV_1343_ = lean_ctor_get(v_W_1339_, 2);
lean_inc(v_WV_1343_);
lean_dec_ref(v_W_1339_);
lean_inc(v_n_1338_);
v___x_1344_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1338_);
v___x_1345_ = lean_apply_1(v_H_1340_, v_p_1341_);
v___x_1346_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1338_, v___x_1344_, v_WV_1343_, v___x_1345_, v_a_1342_);
return v___x_1346_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg___boxed(lean_object* v_n_1347_, lean_object* v_W_1348_, lean_object* v_H_1349_, lean_object* v_p_1350_, lean_object* v_a_1351_){
_start:
{
double v_res_1352_; lean_object* v_r_1353_; 
v_res_1352_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg(v_n_1347_, v_W_1348_, v_H_1349_, v_p_1350_, v_a_1351_);
v_r_1353_ = lean_box_float(v_res_1352_);
return v_r_1353_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1(lean_object* v_n_1354_, lean_object* v_W_1355_, lean_object* v_H_1356_, lean_object* v___y_1357_, lean_object* v___y_1358_){
_start:
{
double v___x_1359_; 
v___x_1359_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg(v_n_1354_, v_W_1355_, v_H_1356_, v___y_1357_, v___y_1358_);
return v___x_1359_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1___boxed(lean_object* v_n_1360_, lean_object* v_W_1361_, lean_object* v_H_1362_, lean_object* v___y_1363_, lean_object* v___y_1364_){
_start:
{
double v_res_1365_; lean_object* v_r_1366_; 
v_res_1365_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1(v_n_1360_, v_W_1361_, v_H_1362_, v___y_1363_, v___y_1364_);
v_r_1366_ = lean_box_float(v_res_1365_);
return v_r_1366_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0(lean_object* v_g_1367_, lean_object* v_q_1368_, lean_object* v_v_1369_, lean_object* v_k_1370_, lean_object* v_c_1371_){
_start:
{
lean_object* v___x_1372_; lean_object* v___x_1373_; double v___x_1374_; double v___x_1375_; double v___x_1376_; 
lean_inc(v_c_1371_);
v___x_1372_ = lean_apply_2(v_g_1367_, v_q_1368_, v_c_1371_);
v___x_1373_ = lean_apply_2(v_v_1369_, v_k_1370_, v_c_1371_);
v___x_1374_ = lean_unbox_float(v___x_1372_);
lean_dec_ref(v___x_1372_);
v___x_1375_ = lean_unbox_float(v___x_1373_);
lean_dec_ref(v___x_1373_);
v___x_1376_ = lean_float_mul(v___x_1374_, v___x_1375_);
return v___x_1376_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0___boxed(lean_object* v_g_1377_, lean_object* v_q_1378_, lean_object* v_v_1379_, lean_object* v_k_1380_, lean_object* v_c_1381_){
_start:
{
double v_res_1382_; lean_object* v_r_1383_; 
v_res_1382_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0(v_g_1377_, v_q_1378_, v_v_1379_, v_k_1380_, v_c_1381_);
v_r_1383_ = lean_box_float(v_res_1382_);
return v_r_1383_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg(lean_object* v_d_1384_, lean_object* v_g_1385_, lean_object* v_v_1386_, lean_object* v_q_1387_, lean_object* v_k_1388_){
_start:
{
lean_object* v___f_1389_; double v___x_1390_; 
v___f_1389_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_1389_, 0, v_g_1385_);
lean_closure_set(v___f_1389_, 1, v_q_1387_);
lean_closure_set(v___f_1389_, 2, v_v_1386_);
lean_closure_set(v___f_1389_, 3, v_k_1388_);
v___x_1390_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_d_1384_, v___f_1389_);
return v___x_1390_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg___boxed(lean_object* v_d_1391_, lean_object* v_g_1392_, lean_object* v_v_1393_, lean_object* v_q_1394_, lean_object* v_k_1395_){
_start:
{
double v_res_1396_; lean_object* v_r_1397_; 
v_res_1396_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg(v_d_1391_, v_g_1392_, v_v_1393_, v_q_1394_, v_k_1395_);
v_r_1397_ = lean_box_float(v_res_1396_);
return v_r_1397_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0(lean_object* v_w_1398_, lean_object* v_w_1399_, lean_object* v_j_1400_, lean_object* v_j_1401_){
_start:
{
lean_object* v___x_1402_; lean_object* v___x_1403_; double v___x_1404_; double v___x_1405_; double v___x_1406_; 
lean_inc(v_j_1401_);
v___x_1402_ = lean_apply_1(v_w_1398_, v_j_1401_);
v___x_1403_ = lean_apply_2(v_w_1399_, v_j_1401_, v_j_1400_);
v___x_1404_ = lean_unbox_float(v___x_1402_);
lean_dec_ref(v___x_1402_);
v___x_1405_ = lean_unbox_float(v___x_1403_);
lean_dec_ref(v___x_1403_);
v___x_1406_ = lean_float_mul(v___x_1404_, v___x_1405_);
return v___x_1406_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0___boxed(lean_object* v_w_1407_, lean_object* v_w_1408_, lean_object* v_j_1409_, lean_object* v_j_1410_){
_start:
{
double v_res_1411_; lean_object* v_r_1412_; 
v_res_1411_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0(v_w_1407_, v_w_1408_, v_j_1409_, v_j_1410_);
v_r_1412_ = lean_box_float(v_res_1411_);
return v_r_1412_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38(lean_object* v_w_1413_, lean_object* v_j_1414_, lean_object* v_n_1415_, lean_object* v_w_1416_){
_start:
{
lean_object* v___f_1417_; double v___x_1418_; 
v___f_1417_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___lam__0___boxed), 4, 3);
lean_closure_set(v___f_1417_, 0, v_w_1416_);
lean_closure_set(v___f_1417_, 1, v_w_1413_);
lean_closure_set(v___f_1417_, 2, v_j_1414_);
v___x_1418_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_n_1415_, v___f_1417_);
return v___x_1418_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38___boxed(lean_object* v_w_1419_, lean_object* v_j_1420_, lean_object* v_n_1421_, lean_object* v_w_1422_){
_start:
{
double v_res_1423_; lean_object* v_r_1424_; 
v_res_1423_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38(v_w_1419_, v_j_1420_, v_n_1421_, v_w_1422_);
v_r_1424_ = lean_box_float(v_res_1423_);
return v_r_1424_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg(lean_object* v_m_1425_, double v_factor_1426_, lean_object* v_w_1427_, lean_object* v_x_1428_, lean_object* v_j_1429_){
_start:
{
double v___x_1430_; double v___x_1431_; 
v___x_1430_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4_spec__7___at___00TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11_spec__38(v_w_1427_, v_j_1429_, v_m_1425_, v_x_1428_);
v___x_1431_ = lean_float_mul(v___x_1430_, v_factor_1426_);
return v___x_1431_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg___boxed(lean_object* v_m_1432_, lean_object* v_factor_1433_, lean_object* v_w_1434_, lean_object* v_x_1435_, lean_object* v_j_1436_){
_start:
{
double v_factor_boxed_1437_; double v_res_1438_; lean_object* v_r_1439_; 
v_factor_boxed_1437_ = lean_unbox_float(v_factor_1433_);
lean_dec_ref(v_factor_1433_);
v_res_1438_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg(v_m_1432_, v_factor_boxed_1437_, v_w_1434_, v_x_1435_, v_j_1436_);
v_r_1439_ = lean_box_float(v_res_1438_);
return v_r_1439_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0(lean_object* v_W_1440_, lean_object* v_x_1441_, lean_object* v___y_1442_){
_start:
{
lean_object* v_v_1443_; lean_object* v___x_1444_; double v___x_1445_; 
v_v_1443_ = lean_ctor_get(v_W_1440_, 4);
lean_inc(v_v_1443_);
lean_dec_ref(v_W_1440_);
v___x_1444_ = lean_apply_1(v_v_1443_, v___y_1442_);
v___x_1445_ = lean_unbox_float(v___x_1444_);
lean_dec_ref(v___x_1444_);
return v___x_1445_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0___boxed(lean_object* v_W_1446_, lean_object* v_x_1447_, lean_object* v___y_1448_){
_start:
{
double v_res_1449_; lean_object* v_r_1450_; 
v_res_1449_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0(v_W_1446_, v_x_1447_, v___y_1448_);
lean_dec(v_x_1447_);
v_r_1450_ = lean_box_float(v_res_1449_);
return v_r_1450_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0(lean_object* v_p_1451_, lean_object* v_v_1452_, lean_object* v_k_1453_){
_start:
{
lean_object* v___x_1454_; lean_object* v___x_1455_; double v___x_1456_; double v___x_1457_; double v___x_1458_; 
lean_inc(v_k_1453_);
v___x_1454_ = lean_apply_1(v_p_1451_, v_k_1453_);
v___x_1455_ = lean_apply_1(v_v_1452_, v_k_1453_);
v___x_1456_ = lean_unbox_float(v___x_1454_);
lean_dec_ref(v___x_1454_);
v___x_1457_ = lean_unbox_float(v___x_1455_);
lean_dec_ref(v___x_1455_);
v___x_1458_ = lean_float_mul(v___x_1456_, v___x_1457_);
return v___x_1458_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0___boxed(lean_object* v_p_1459_, lean_object* v_v_1460_, lean_object* v_k_1461_){
_start:
{
double v_res_1462_; lean_object* v_r_1463_; 
v_res_1462_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0(v_p_1459_, v_v_1460_, v_k_1461_);
v_r_1463_ = lean_box_float(v_res_1462_);
return v_r_1463_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33(lean_object* v_T_1464_, lean_object* v_p_1465_, lean_object* v_v_1466_){
_start:
{
lean_object* v___f_1467_; double v___x_1468_; 
v___f_1467_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___lam__0___boxed), 3, 2);
lean_closure_set(v___f_1467_, 0, v_p_1465_);
lean_closure_set(v___f_1467_, 1, v_v_1466_);
v___x_1468_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_T_1464_, v___f_1467_);
return v___x_1468_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33___boxed(lean_object* v_T_1469_, lean_object* v_p_1470_, lean_object* v_v_1471_){
_start:
{
double v_res_1472_; lean_object* v_r_1473_; 
v_res_1472_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33(v_T_1469_, v_p_1470_, v_v_1471_);
v_r_1473_ = lean_box_float(v_res_1472_);
return v_r_1473_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0(lean_object* v_v_1474_, lean_object* v_c_1475_, lean_object* v_k_1476_){
_start:
{
lean_object* v___x_1477_; double v___x_1478_; 
v___x_1477_ = lean_apply_2(v_v_1474_, v_k_1476_, v_c_1475_);
v___x_1478_ = lean_unbox_float(v___x_1477_);
lean_dec_ref(v___x_1477_);
return v___x_1478_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0___boxed(lean_object* v_v_1479_, lean_object* v_c_1480_, lean_object* v_k_1481_){
_start:
{
double v_res_1482_; lean_object* v_r_1483_; 
v_res_1482_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0(v_v_1479_, v_c_1480_, v_k_1481_);
v_r_1483_ = lean_box_float(v_res_1482_);
return v_r_1483_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg(lean_object* v_Tk_1484_, lean_object* v_p_1485_, lean_object* v_v_1486_, lean_object* v_q_1487_, lean_object* v_c_1488_){
_start:
{
lean_object* v___f_1489_; lean_object* v___x_1490_; double v___x_1491_; 
v___f_1489_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_1489_, 0, v_v_1486_);
lean_closure_set(v___f_1489_, 1, v_c_1488_);
v___x_1490_ = lean_apply_1(v_p_1485_, v_q_1487_);
v___x_1491_ = lp_TensorEngine_TensorEngine_Ops_attend___at___00TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19_spec__33(v_Tk_1484_, v___x_1490_, v___f_1489_);
return v___x_1491_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg___boxed(lean_object* v_Tk_1492_, lean_object* v_p_1493_, lean_object* v_v_1494_, lean_object* v_q_1495_, lean_object* v_c_1496_){
_start:
{
double v_res_1497_; lean_object* v_r_1498_; 
v_res_1497_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg(v_Tk_1492_, v_p_1493_, v_v_1494_, v_q_1495_, v_c_1496_);
v_r_1498_ = lean_box_float(v_res_1497_);
return v_r_1498_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0(lean_object* v_S_1499_, lean_object* v_n_1500_, lean_object* v_W_1501_, lean_object* v_H_1502_, lean_object* v___y_1503_, lean_object* v___y_1504_){
_start:
{
double v___x_1505_; 
v___x_1505_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7(v_S_1499_, v_n_1500_, v_W_1501_, v_H_1502_, v___y_1503_, v___y_1504_);
return v___x_1505_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0___boxed(lean_object* v_S_1506_, lean_object* v_n_1507_, lean_object* v_W_1508_, lean_object* v_H_1509_, lean_object* v___y_1510_, lean_object* v___y_1511_){
_start:
{
double v_res_1512_; lean_object* v_r_1513_; 
v_res_1512_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0(v_S_1506_, v_n_1507_, v_W_1508_, v_H_1509_, v___y_1510_, v___y_1511_);
lean_dec(v_S_1506_);
v_r_1513_ = lean_box_float(v_res_1512_);
return v_r_1513_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg(lean_object* v_q_1514_, lean_object* v_s_1515_, double v_x_1516_, lean_object* v_x_1517_){
_start:
{
if (lean_obj_tag(v_x_1517_) == 0)
{
lean_dec_ref(v_s_1515_);
return v_x_1516_;
}
else
{
lean_object* v_head_1518_; lean_object* v_tail_1519_; uint8_t v___x_1520_; 
v_head_1518_ = lean_ctor_get(v_x_1517_, 0);
lean_inc(v_head_1518_);
v_tail_1519_ = lean_ctor_get(v_x_1517_, 1);
lean_inc(v_tail_1519_);
lean_dec_ref_known(v_x_1517_, 2);
v___x_1520_ = lean_nat_dec_le(v_head_1518_, v_q_1514_);
if (v___x_1520_ == 0)
{
lean_dec(v_head_1518_);
v_x_1517_ = v_tail_1519_;
goto _start;
}
else
{
lean_object* v___x_1522_; double v___x_1523_; uint8_t v___x_1524_; 
lean_inc_ref(v_s_1515_);
v___x_1522_ = lean_apply_1(v_s_1515_, v_head_1518_);
v___x_1523_ = lean_unbox_float(v___x_1522_);
v___x_1524_ = lean_float_decLe(v_x_1516_, v___x_1523_);
if (v___x_1524_ == 0)
{
lean_dec_ref(v___x_1522_);
v_x_1517_ = v_tail_1519_;
goto _start;
}
else
{
double v___x_1526_; 
v___x_1526_ = lean_unbox_float(v___x_1522_);
lean_dec_ref(v___x_1522_);
v_x_1516_ = v___x_1526_;
v_x_1517_ = v_tail_1519_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg___boxed(lean_object* v_q_1528_, lean_object* v_s_1529_, lean_object* v_x_1530_, lean_object* v_x_1531_){
_start:
{
double v_x_5964__boxed_1532_; double v_res_1533_; lean_object* v_r_1534_; 
v_x_5964__boxed_1532_ = lean_unbox_float(v_x_1530_);
lean_dec_ref(v_x_1530_);
v_res_1533_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg(v_q_1528_, v_s_1529_, v_x_5964__boxed_1532_, v_x_1531_);
lean_dec(v_q_1528_);
v_r_1534_ = lean_box_float(v_res_1533_);
return v_r_1534_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42(lean_object* v_T_1535_, lean_object* v_q_1536_, lean_object* v_s_1537_){
_start:
{
lean_object* v___x_1538_; lean_object* v___x_1539_; double v___x_1540_; double v___x_1541_; 
lean_inc_ref(v_s_1537_);
lean_inc(v_q_1536_);
v___x_1538_ = lean_apply_1(v_s_1537_, v_q_1536_);
v___x_1539_ = l_List_finRange(v_T_1535_);
v___x_1540_ = lean_unbox_float(v___x_1538_);
lean_dec_ref(v___x_1538_);
v___x_1541_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg(v_q_1536_, v_s_1537_, v___x_1540_, v___x_1539_);
lean_dec(v_q_1536_);
return v___x_1541_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42___boxed(lean_object* v_T_1542_, lean_object* v_q_1543_, lean_object* v_s_1544_){
_start:
{
double v_res_1545_; lean_object* v_r_1546_; 
v_res_1545_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42(v_T_1542_, v_q_1543_, v_s_1544_);
v_r_1546_ = lean_box_float(v_res_1545_);
return v_r_1546_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31(lean_object* v_T_1547_, lean_object* v_q_1548_, lean_object* v_s_1549_, lean_object* v_k_1550_){
_start:
{
uint8_t v___x_1551_; 
v___x_1551_ = lean_nat_dec_le(v_k_1550_, v_q_1548_);
if (v___x_1551_ == 0)
{
double v___x_1552_; 
lean_dec(v_k_1550_);
lean_dec_ref(v_s_1549_);
lean_dec(v_q_1548_);
lean_dec(v_T_1547_);
v___x_1552_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14___closed__0);
return v___x_1552_;
}
else
{
lean_object* v___x_1553_; double v___x_1554_; double v___x_1555_; double v___x_1556_; double v___x_1557_; 
lean_inc_ref(v_s_1549_);
v___x_1553_ = lean_apply_1(v_s_1549_, v_k_1550_);
v___x_1554_ = lp_TensorEngine_TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42(v_T_1547_, v_q_1548_, v_s_1549_);
v___x_1555_ = lean_unbox_float(v___x_1553_);
lean_dec_ref(v___x_1553_);
v___x_1556_ = lean_float_sub(v___x_1555_, v___x_1554_);
v___x_1557_ = exp(v___x_1556_);
return v___x_1557_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31___boxed(lean_object* v_T_1558_, lean_object* v_q_1559_, lean_object* v_s_1560_, lean_object* v_k_1561_){
_start:
{
double v_res_1562_; lean_object* v_r_1563_; 
v_res_1562_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31(v_T_1558_, v_q_1559_, v_s_1560_, v_k_1561_);
v_r_1563_ = lean_box_float(v_res_1562_);
return v_r_1563_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0(lean_object* v_T_1564_, lean_object* v_q_1565_, lean_object* v_s_1566_, lean_object* v___y_1567_){
_start:
{
double v___x_1568_; 
v___x_1568_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31(v_T_1564_, v_q_1565_, v_s_1566_, v___y_1567_);
return v___x_1568_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0___boxed(lean_object* v_T_1569_, lean_object* v_q_1570_, lean_object* v_s_1571_, lean_object* v___y_1572_){
_start:
{
double v_res_1573_; lean_object* v_r_1574_; 
v_res_1573_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0(v_T_1569_, v_q_1570_, v_s_1571_, v___y_1572_);
v_r_1574_ = lean_box_float(v_res_1573_);
return v_r_1574_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(lean_object* v_T_1575_, lean_object* v_q_1576_, lean_object* v_s_1577_, lean_object* v_k_1578_){
_start:
{
lean_object* v___f_1579_; double v___x_1580_; double v___x_1581_; double v___x_1582_; 
lean_inc_ref(v_s_1577_);
lean_inc(v_q_1576_);
lean_inc_n(v_T_1575_, 2);
v___f_1579_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___lam__0___boxed), 4, 3);
lean_closure_set(v___f_1579_, 0, v_T_1575_);
lean_closure_set(v___f_1579_, 1, v_q_1576_);
lean_closure_set(v___f_1579_, 2, v_s_1577_);
v___x_1580_ = lp_TensorEngine_TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31(v_T_1575_, v_q_1576_, v_s_1577_, v_k_1578_);
v___x_1581_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_T_1575_, v___f_1579_);
v___x_1582_ = lean_float_div(v___x_1580_, v___x_1581_);
return v___x_1582_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18___boxed(lean_object* v_T_1583_, lean_object* v_q_1584_, lean_object* v_s_1585_, lean_object* v_k_1586_){
_start:
{
double v_res_1587_; lean_object* v_r_1588_; 
v_res_1587_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(v_T_1583_, v_q_1584_, v_s_1585_, v_k_1586_);
v_r_1588_ = lean_box_float(v_res_1587_);
return v_r_1588_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11(lean_object* v_T_1589_, lean_object* v_s_1590_, lean_object* v_q_1591_, lean_object* v_a_1592_){
_start:
{
lean_object* v___x_1593_; double v___x_1594_; 
lean_inc(v_q_1591_);
v___x_1593_ = lean_apply_1(v_s_1590_, v_q_1591_);
v___x_1594_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(v_T_1589_, v_q_1591_, v___x_1593_, v_a_1592_);
return v___x_1594_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11___boxed(lean_object* v_T_1595_, lean_object* v_s_1596_, lean_object* v_q_1597_, lean_object* v_a_1598_){
_start:
{
double v_res_1599_; lean_object* v_r_1600_; 
v_res_1599_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11(v_T_1595_, v_s_1596_, v_q_1597_, v_a_1598_);
v_r_1600_ = lean_box_float(v_res_1599_);
return v_r_1600_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5(lean_object* v_S_1601_, lean_object* v_n_1602_, lean_object* v_W_1603_, lean_object* v_H_1604_, lean_object* v_a_1605_, lean_object* v_a_1606_){
_start:
{
lean_object* v___f_1607_; double v___x_1608_; 
lean_inc(v_S_1601_);
v___f_1607_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0___boxed), 6, 4);
lean_closure_set(v___f_1607_, 0, v_S_1601_);
lean_closure_set(v___f_1607_, 1, v_n_1602_);
lean_closure_set(v___f_1607_, 2, v_W_1603_);
lean_closure_set(v___f_1607_, 3, v_H_1604_);
v___x_1608_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11(v_S_1601_, v___f_1607_, v_a_1605_, v_a_1606_);
return v___x_1608_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___boxed(lean_object* v_S_1609_, lean_object* v_n_1610_, lean_object* v_W_1611_, lean_object* v_H_1612_, lean_object* v_a_1613_, lean_object* v_a_1614_){
_start:
{
double v_res_1615_; lean_object* v_r_1616_; 
v_res_1615_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5(v_S_1609_, v_n_1610_, v_W_1611_, v_H_1612_, v_a_1613_, v_a_1614_);
v_r_1616_ = lean_box_float(v_res_1615_);
return v_r_1616_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0(lean_object* v_S_1617_, lean_object* v_n_1618_, lean_object* v_W_1619_, lean_object* v_H_1620_, lean_object* v___y_1621_, lean_object* v___y_1622_){
_start:
{
double v___x_1623_; 
v___x_1623_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5(v_S_1617_, v_n_1618_, v_W_1619_, v_H_1620_, v___y_1621_, v___y_1622_);
return v___x_1623_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0___boxed(lean_object* v_S_1624_, lean_object* v_n_1625_, lean_object* v_W_1626_, lean_object* v_H_1627_, lean_object* v___y_1628_, lean_object* v___y_1629_){
_start:
{
double v_res_1630_; lean_object* v_r_1631_; 
v_res_1630_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0(v_S_1624_, v_n_1625_, v_W_1626_, v_H_1627_, v___y_1628_, v___y_1629_);
v_r_1631_ = lean_box_float(v_res_1630_);
return v_r_1631_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5(lean_object* v_S_1632_, lean_object* v_n_1633_, lean_object* v_W_1634_, lean_object* v_H_1635_, lean_object* v_a_1636_, lean_object* v_a_1637_){
_start:
{
lean_object* v___f_1638_; lean_object* v___f_1639_; double v___x_1640_; 
lean_inc_ref(v_H_1635_);
lean_inc_ref(v_W_1634_);
lean_inc(v_n_1633_);
lean_inc(v_S_1632_);
v___f_1638_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0___boxed), 6, 4);
lean_closure_set(v___f_1638_, 0, v_S_1632_);
lean_closure_set(v___f_1638_, 1, v_n_1633_);
lean_closure_set(v___f_1638_, 2, v_W_1634_);
lean_closure_set(v___f_1638_, 3, v_H_1635_);
v___f_1639_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1___boxed), 5, 3);
lean_closure_set(v___f_1639_, 0, v_n_1633_);
lean_closure_set(v___f_1639_, 1, v_W_1634_);
lean_closure_set(v___f_1639_, 2, v_H_1635_);
v___x_1640_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg(v_S_1632_, v___f_1638_, v___f_1639_, v_a_1636_, v_a_1637_);
return v___x_1640_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___boxed(lean_object* v_S_1641_, lean_object* v_n_1642_, lean_object* v_W_1643_, lean_object* v_H_1644_, lean_object* v_a_1645_, lean_object* v_a_1646_){
_start:
{
double v_res_1647_; lean_object* v_r_1648_; 
v_res_1647_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5(v_S_1641_, v_n_1642_, v_W_1643_, v_H_1644_, v_a_1645_, v_a_1646_);
v_r_1648_ = lean_box_float(v_res_1647_);
return v_r_1648_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0(lean_object* v_S_1649_, lean_object* v_n_1650_, lean_object* v_W_1651_, lean_object* v_H_1652_, lean_object* v_p_1653_, lean_object* v___y_1654_){
_start:
{
double v___x_1655_; 
v___x_1655_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5(v_S_1649_, v_n_1650_, v_W_1651_, v_H_1652_, v_p_1653_, v___y_1654_);
return v___x_1655_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0___boxed(lean_object* v_S_1656_, lean_object* v_n_1657_, lean_object* v_W_1658_, lean_object* v_H_1659_, lean_object* v_p_1660_, lean_object* v___y_1661_){
_start:
{
double v_res_1662_; lean_object* v_r_1663_; 
v_res_1662_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0(v_S_1656_, v_n_1657_, v_W_1658_, v_H_1659_, v_p_1660_, v___y_1661_);
v_r_1663_ = lean_box_float(v_res_1662_);
return v_r_1663_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3(lean_object* v_S_1664_, lean_object* v_n_1665_, lean_object* v_W_1666_, lean_object* v_H_1667_, lean_object* v_p_1668_, lean_object* v_a_1669_){
_start:
{
lean_object* v_WO_1670_; lean_object* v___f_1671_; double v___x_1672_; double v___x_1673_; 
v_WO_1670_ = lean_ctor_get(v_W_1666_, 3);
lean_inc(v_WO_1670_);
lean_inc_n(v_n_1665_, 2);
v___f_1671_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___lam__0___boxed), 6, 5);
lean_closure_set(v___f_1671_, 0, v_S_1664_);
lean_closure_set(v___f_1671_, 1, v_n_1665_);
lean_closure_set(v___f_1671_, 2, v_W_1666_);
lean_closure_set(v___f_1671_, 3, v_H_1667_);
lean_closure_set(v___f_1671_, 4, v_p_1668_);
v___x_1672_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1665_);
v___x_1673_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1665_, v___x_1672_, v_WO_1670_, v___f_1671_, v_a_1669_);
return v___x_1673_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3___boxed(lean_object* v_S_1674_, lean_object* v_n_1675_, lean_object* v_W_1676_, lean_object* v_H_1677_, lean_object* v_p_1678_, lean_object* v_a_1679_){
_start:
{
double v_res_1680_; lean_object* v_r_1681_; 
v_res_1680_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3(v_S_1674_, v_n_1675_, v_W_1676_, v_H_1677_, v_p_1678_, v_a_1679_);
v_r_1681_ = lean_box_float(v_res_1680_);
return v_r_1681_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1(lean_object* v_S_1682_, lean_object* v_n_1683_, lean_object* v_W_1684_, lean_object* v_H_1685_, lean_object* v_p_1686_, lean_object* v___y_1687_){
_start:
{
double v___x_1688_; 
v___x_1688_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3(v_S_1682_, v_n_1683_, v_W_1684_, v_H_1685_, v_p_1686_, v___y_1687_);
return v___x_1688_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1___boxed(lean_object* v_S_1689_, lean_object* v_n_1690_, lean_object* v_W_1691_, lean_object* v_H_1692_, lean_object* v_p_1693_, lean_object* v___y_1694_){
_start:
{
double v_res_1695_; lean_object* v_r_1696_; 
v_res_1695_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1(v_S_1689_, v_n_1690_, v_W_1691_, v_H_1692_, v_p_1693_, v___y_1694_);
v_r_1696_ = lean_box_float(v_res_1695_);
return v_r_1696_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(lean_object* v_S_1697_, lean_object* v_n_1698_, lean_object* v_W_1699_, lean_object* v_H_1700_, lean_object* v_p_1701_){
_start:
{
lean_object* v___f_1702_; lean_object* v___f_1703_; double v___x_1704_; lean_object* v___x_1705_; double v___x_1706_; 
lean_inc_ref(v_W_1699_);
v___f_1702_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__0___boxed), 3, 1);
lean_closure_set(v___f_1702_, 0, v_W_1699_);
lean_inc_n(v_n_1698_, 2);
v___f_1703_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___lam__1___boxed), 6, 5);
lean_closure_set(v___f_1703_, 0, v_S_1697_);
lean_closure_set(v___f_1703_, 1, v_n_1698_);
lean_closure_set(v___f_1703_, 2, v_W_1699_);
lean_closure_set(v___f_1703_, 3, v_H_1700_);
lean_closure_set(v___f_1703_, 4, v_p_1701_);
v___x_1704_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_1698_);
v___x_1705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___redArg___closed__0);
v___x_1706_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_1698_, v___x_1704_, v___f_1702_, v___f_1703_, v___x_1705_);
return v___x_1706_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2___boxed(lean_object* v_S_1707_, lean_object* v_n_1708_, lean_object* v_W_1709_, lean_object* v_H_1710_, lean_object* v_p_1711_){
_start:
{
double v_res_1712_; lean_object* v_r_1713_; 
v_res_1712_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(v_S_1707_, v_n_1708_, v_W_1709_, v_H_1710_, v_p_1711_);
v_r_1713_ = lean_box_float(v_res_1712_);
return v_r_1713_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10(lean_object* v_S_1714_, lean_object* v_n_1715_, lean_object* v_dl_1716_, lean_object* v_W_1717_, lean_object* v_H_1718_, lean_object* v_p_1719_, lean_object* v_i_1720_){
_start:
{
lean_object* v_v_1721_; double v___x_1722_; lean_object* v___x_1723_; lean_object* v___x_1724_; double v___x_1725_; double v___x_1726_; double v___x_1727_; lean_object* v___x_1728_; double v___x_1729_; double v___x_1730_; 
v_v_1721_ = lean_ctor_get(v_W_1717_, 4);
lean_inc(v_v_1721_);
lean_inc(v_p_1719_);
lean_inc(v_n_1715_);
v___x_1722_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(v_S_1714_, v_n_1715_, v_W_1717_, v_H_1718_, v_p_1719_);
v___x_1723_ = lean_box_float(v___x_1722_);
v___x_1724_ = lean_apply_2(v_dl_1716_, v_p_1719_, v___x_1723_);
v___x_1725_ = lean_float_of_nat(v_n_1715_);
v___x_1726_ = lean_unbox_float(v___x_1724_);
lean_dec_ref(v___x_1724_);
v___x_1727_ = lean_float_div(v___x_1726_, v___x_1725_);
v___x_1728_ = lean_apply_1(v_v_1721_, v_i_1720_);
v___x_1729_ = lean_unbox_float(v___x_1728_);
lean_dec_ref(v___x_1728_);
v___x_1730_ = lean_float_mul(v___x_1727_, v___x_1729_);
return v___x_1730_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10___boxed(lean_object* v_S_1731_, lean_object* v_n_1732_, lean_object* v_dl_1733_, lean_object* v_W_1734_, lean_object* v_H_1735_, lean_object* v_p_1736_, lean_object* v_i_1737_){
_start:
{
double v_res_1738_; lean_object* v_r_1739_; 
v_res_1738_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10(v_S_1731_, v_n_1732_, v_dl_1733_, v_W_1734_, v_H_1735_, v_p_1736_, v_i_1737_);
v_r_1739_ = lean_box_float(v_res_1738_);
return v_r_1739_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0(lean_object* v_S_1740_, lean_object* v_n_1741_, lean_object* v_dl_1742_, lean_object* v_W_1743_, lean_object* v_H_1744_, lean_object* v_p_1745_, lean_object* v___y_1746_){
_start:
{
double v___x_1747_; 
v___x_1747_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10(v_S_1740_, v_n_1741_, v_dl_1742_, v_W_1743_, v_H_1744_, v_p_1745_, v___y_1746_);
return v___x_1747_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0___boxed(lean_object* v_S_1748_, lean_object* v_n_1749_, lean_object* v_dl_1750_, lean_object* v_W_1751_, lean_object* v_H_1752_, lean_object* v_p_1753_, lean_object* v___y_1754_){
_start:
{
double v_res_1755_; lean_object* v_r_1756_; 
v_res_1755_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0(v_S_1748_, v_n_1749_, v_dl_1750_, v_W_1751_, v_H_1752_, v_p_1753_, v___y_1754_);
v_r_1756_ = lean_box_float(v_res_1755_);
return v_r_1756_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6(lean_object* v_S_1757_, lean_object* v_n_1758_, lean_object* v_dl_1759_, lean_object* v_W_1760_, lean_object* v_H_1761_, lean_object* v_p_1762_, lean_object* v_a_1763_){
_start:
{
lean_object* v_WO_1764_; lean_object* v___f_1765_; double v___x_1766_; double v___x_1767_; 
v_WO_1764_ = lean_ctor_get(v_W_1760_, 3);
lean_inc(v_WO_1764_);
lean_inc_n(v_n_1758_, 2);
v___f_1765_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___lam__0___boxed), 7, 6);
lean_closure_set(v___f_1765_, 0, v_S_1757_);
lean_closure_set(v___f_1765_, 1, v_n_1758_);
lean_closure_set(v___f_1765_, 2, v_dl_1759_);
lean_closure_set(v___f_1765_, 3, v_W_1760_);
lean_closure_set(v___f_1765_, 4, v_H_1761_);
lean_closure_set(v___f_1765_, 5, v_p_1762_);
v___x_1766_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_1758_);
v___x_1767_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg(v_n_1758_, v___x_1766_, v_WO_1764_, v___f_1765_, v_a_1763_);
return v___x_1767_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6___boxed(lean_object* v_S_1768_, lean_object* v_n_1769_, lean_object* v_dl_1770_, lean_object* v_W_1771_, lean_object* v_H_1772_, lean_object* v_p_1773_, lean_object* v_a_1774_){
_start:
{
double v_res_1775_; lean_object* v_r_1776_; 
v_res_1775_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6(v_S_1768_, v_n_1769_, v_dl_1770_, v_W_1771_, v_H_1772_, v_p_1773_, v_a_1774_);
v_r_1776_ = lean_box_float(v_res_1775_);
return v_r_1776_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0(lean_object* v_S_1777_, lean_object* v_n_1778_, lean_object* v_dl_1779_, lean_object* v_W_1780_, lean_object* v_H_1781_, lean_object* v___y_1782_, lean_object* v___y_1783_){
_start:
{
double v___x_1784_; 
v___x_1784_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6(v_S_1777_, v_n_1778_, v_dl_1779_, v_W_1780_, v_H_1781_, v___y_1782_, v___y_1783_);
return v___x_1784_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0___boxed(lean_object* v_S_1785_, lean_object* v_n_1786_, lean_object* v_dl_1787_, lean_object* v_W_1788_, lean_object* v_H_1789_, lean_object* v___y_1790_, lean_object* v___y_1791_){
_start:
{
double v_res_1792_; lean_object* v_r_1793_; 
v_res_1792_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0(v_S_1785_, v_n_1786_, v_dl_1787_, v_W_1788_, v_H_1789_, v___y_1790_, v___y_1791_);
v_r_1793_ = lean_box_float(v_res_1792_);
return v_r_1793_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3(lean_object* v_S_1794_, lean_object* v_n_1795_, lean_object* v_dl_1796_, lean_object* v_W_1797_, lean_object* v_H_1798_, lean_object* v_a_1799_, lean_object* v_a_1800_){
_start:
{
lean_object* v___f_1801_; lean_object* v___f_1802_; double v___x_1803_; 
lean_inc_ref(v_H_1798_);
lean_inc_ref(v_W_1797_);
lean_inc_n(v_n_1795_, 2);
v___f_1801_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0___boxed), 7, 5);
lean_closure_set(v___f_1801_, 0, v_S_1794_);
lean_closure_set(v___f_1801_, 1, v_n_1795_);
lean_closure_set(v___f_1801_, 2, v_dl_1796_);
lean_closure_set(v___f_1801_, 3, v_W_1797_);
lean_closure_set(v___f_1801_, 4, v_H_1798_);
v___f_1802_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__1___boxed), 5, 3);
lean_closure_set(v___f_1802_, 0, v_n_1795_);
lean_closure_set(v___f_1802_, 1, v_W_1797_);
lean_closure_set(v___f_1802_, 2, v_H_1798_);
v___x_1803_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg(v_n_1795_, v___f_1801_, v___f_1802_, v_a_1799_, v_a_1800_);
return v___x_1803_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___boxed(lean_object* v_S_1804_, lean_object* v_n_1805_, lean_object* v_dl_1806_, lean_object* v_W_1807_, lean_object* v_H_1808_, lean_object* v_a_1809_, lean_object* v_a_1810_){
_start:
{
double v_res_1811_; lean_object* v_r_1812_; 
v_res_1811_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3(v_S_1804_, v_n_1805_, v_dl_1806_, v_W_1807_, v_H_1808_, v_a_1809_, v_a_1810_);
v_r_1812_ = lean_box_float(v_res_1811_);
return v_r_1812_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg(lean_object* v_S_1813_, lean_object* v_n_1814_, lean_object* v_y_1815_, lean_object* v___x_1816_, lean_object* v_H_1817_, lean_object* v_a_1818_, lean_object* v_as_x27_1819_, lean_object* v_b_1820_){
_start:
{
if (lean_obj_tag(v_as_x27_1819_) == 0)
{
lean_dec(v_a_1818_);
lean_dec_ref(v_H_1817_);
lean_dec_ref(v___x_1816_);
lean_dec_ref(v_y_1815_);
lean_dec(v_n_1814_);
lean_dec(v_S_1813_);
return v_b_1820_;
}
else
{
lean_object* v_head_1821_; lean_object* v_tail_1822_; lean_object* v___x_1823_; lean_object* v_tok_1824_; lean_object* v___x_1825_; lean_object* v_dl_1826_; double v___x_1827_; lean_object* v___x_1828_; lean_object* v___x_1829_; 
v_head_1821_ = lean_ctor_get(v_as_x27_1819_, 0);
v_tail_1822_ = lean_ctor_get(v_as_x27_1819_, 1);
v___x_1823_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_1817_);
lean_inc_n(v_n_1814_, 2);
v_tok_1824_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_1824_, 0, v_n_1814_);
lean_closure_set(v_tok_1824_, 1, v___x_1823_);
lean_closure_set(v_tok_1824_, 2, v_H_1817_);
v___x_1825_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_y_1815_);
v_dl_1826_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1___boxed), 4, 2);
lean_closure_set(v_dl_1826_, 0, v___x_1825_);
lean_closure_set(v_dl_1826_, 1, v_y_1815_);
lean_inc(v_head_1821_);
lean_inc(v_a_1818_);
lean_inc_ref(v___x_1816_);
lean_inc(v_S_1813_);
v___x_1827_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3(v_S_1813_, v_n_1814_, v_dl_1826_, v___x_1816_, v_tok_1824_, v_a_1818_, v_head_1821_);
v___x_1828_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(v___x_1827_);
v___x_1829_ = lean_array_push(v_b_1820_, v___x_1828_);
v_as_x27_1819_ = v_tail_1822_;
v_b_1820_ = v___x_1829_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___boxed(lean_object* v_S_1831_, lean_object* v_n_1832_, lean_object* v_y_1833_, lean_object* v___x_1834_, lean_object* v_H_1835_, lean_object* v_a_1836_, lean_object* v_as_x27_1837_, lean_object* v_b_1838_){
_start:
{
lean_object* v_res_1839_; 
v_res_1839_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg(v_S_1831_, v_n_1832_, v_y_1833_, v___x_1834_, v_H_1835_, v_a_1836_, v_as_x27_1837_, v_b_1838_);
lean_dec(v_as_x27_1837_);
return v_res_1839_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(lean_object* v_S_1840_, lean_object* v_n_1841_, lean_object* v_y_1842_, lean_object* v___x_1843_, lean_object* v_H_1844_, lean_object* v___x_1845_, lean_object* v_as_x27_1846_, lean_object* v_b_1847_){
_start:
{
if (lean_obj_tag(v_as_x27_1846_) == 0)
{
lean_dec_ref(v_H_1844_);
lean_dec_ref(v___x_1843_);
lean_dec_ref(v_y_1842_);
lean_dec(v_n_1841_);
lean_dec(v_S_1840_);
return v_b_1847_;
}
else
{
lean_object* v_head_1848_; lean_object* v_tail_1849_; lean_object* v___x_1850_; 
v_head_1848_ = lean_ctor_get(v_as_x27_1846_, 0);
v_tail_1849_ = lean_ctor_get(v_as_x27_1846_, 1);
lean_inc(v_head_1848_);
lean_inc_ref(v_H_1844_);
lean_inc_ref(v___x_1843_);
lean_inc_ref(v_y_1842_);
lean_inc(v_n_1841_);
lean_inc(v_S_1840_);
v___x_1850_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg(v_S_1840_, v_n_1841_, v_y_1842_, v___x_1843_, v_H_1844_, v_head_1848_, v___x_1845_, v_b_1847_);
v_as_x27_1846_ = v_tail_1849_;
v_b_1847_ = v___x_1850_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg___boxed(lean_object* v_S_1852_, lean_object* v_n_1853_, lean_object* v_y_1854_, lean_object* v___x_1855_, lean_object* v_H_1856_, lean_object* v___x_1857_, lean_object* v_as_x27_1858_, lean_object* v_b_1859_){
_start:
{
lean_object* v_res_1860_; 
v_res_1860_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(v_S_1852_, v_n_1853_, v_y_1854_, v___x_1855_, v_H_1856_, v___x_1857_, v_as_x27_1858_, v_b_1859_);
lean_dec(v_as_x27_1858_);
lean_dec(v___x_1857_);
return v_res_1860_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg(lean_object* v_S_1861_, lean_object* v_n_1862_, lean_object* v___x_1863_, lean_object* v_H_1864_, lean_object* v_a_1865_, lean_object* v_as_x27_1866_, lean_object* v_b_1867_){
_start:
{
if (lean_obj_tag(v_as_x27_1866_) == 0)
{
lean_dec(v_a_1865_);
lean_dec_ref(v_H_1864_);
lean_dec_ref(v___x_1863_);
lean_dec(v_n_1862_);
lean_dec(v_S_1861_);
return v_b_1867_;
}
else
{
lean_object* v_head_1868_; lean_object* v_tail_1869_; lean_object* v___x_1870_; lean_object* v_tok_1871_; double v___x_1872_; lean_object* v___x_1873_; lean_object* v___x_1874_; 
v_head_1868_ = lean_ctor_get(v_as_x27_1866_, 0);
v_tail_1869_ = lean_ctor_get(v_as_x27_1866_, 1);
v___x_1870_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_1864_);
lean_inc_n(v_n_1862_, 2);
v_tok_1871_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_1871_, 0, v_n_1862_);
lean_closure_set(v_tok_1871_, 1, v___x_1870_);
lean_closure_set(v_tok_1871_, 2, v_H_1864_);
lean_inc(v_head_1868_);
lean_inc(v_a_1865_);
lean_inc_ref(v___x_1863_);
lean_inc(v_S_1861_);
v___x_1872_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5(v_S_1861_, v_n_1862_, v___x_1863_, v_tok_1871_, v_a_1865_, v_head_1868_);
v___x_1873_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(v___x_1872_);
v___x_1874_ = lean_array_push(v_b_1867_, v___x_1873_);
v_as_x27_1866_ = v_tail_1869_;
v_b_1867_ = v___x_1874_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg___boxed(lean_object* v_S_1876_, lean_object* v_n_1877_, lean_object* v___x_1878_, lean_object* v_H_1879_, lean_object* v_a_1880_, lean_object* v_as_x27_1881_, lean_object* v_b_1882_){
_start:
{
lean_object* v_res_1883_; 
v_res_1883_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg(v_S_1876_, v_n_1877_, v___x_1878_, v_H_1879_, v_a_1880_, v_as_x27_1881_, v_b_1882_);
lean_dec(v_as_x27_1881_);
return v_res_1883_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(lean_object* v_S_1884_, lean_object* v_n_1885_, lean_object* v___x_1886_, lean_object* v_H_1887_, lean_object* v___x_1888_, lean_object* v_as_x27_1889_, lean_object* v_b_1890_){
_start:
{
if (lean_obj_tag(v_as_x27_1889_) == 0)
{
lean_dec_ref(v_H_1887_);
lean_dec_ref(v___x_1886_);
lean_dec(v_n_1885_);
lean_dec(v_S_1884_);
return v_b_1890_;
}
else
{
lean_object* v_head_1891_; lean_object* v_tail_1892_; lean_object* v___x_1893_; 
v_head_1891_ = lean_ctor_get(v_as_x27_1889_, 0);
v_tail_1892_ = lean_ctor_get(v_as_x27_1889_, 1);
lean_inc(v_head_1891_);
lean_inc_ref(v_H_1887_);
lean_inc_ref(v___x_1886_);
lean_inc(v_n_1885_);
lean_inc(v_S_1884_);
v___x_1893_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg(v_S_1884_, v_n_1885_, v___x_1886_, v_H_1887_, v_head_1891_, v___x_1888_, v_b_1890_);
v_as_x27_1889_ = v_tail_1892_;
v_b_1890_ = v___x_1893_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg___boxed(lean_object* v_S_1895_, lean_object* v_n_1896_, lean_object* v___x_1897_, lean_object* v_H_1898_, lean_object* v___x_1899_, lean_object* v_as_x27_1900_, lean_object* v_b_1901_){
_start:
{
lean_object* v_res_1902_; 
v_res_1902_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(v_S_1895_, v_n_1896_, v___x_1897_, v_H_1898_, v___x_1899_, v_as_x27_1900_, v_b_1901_);
lean_dec(v_as_x27_1900_);
lean_dec(v___x_1899_);
return v_res_1902_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg(lean_object* v_g_1903_, lean_object* v_a_1904_, lean_object* v_as_x27_1905_, lean_object* v_b_1906_){
_start:
{
if (lean_obj_tag(v_as_x27_1905_) == 0)
{
lean_dec(v_a_1904_);
lean_dec_ref(v_g_1903_);
return v_b_1906_;
}
else
{
lean_object* v_head_1907_; lean_object* v_tail_1908_; lean_object* v___x_1909_; lean_object* v___x_1910_; 
v_head_1907_ = lean_ctor_get(v_as_x27_1905_, 0);
v_tail_1908_ = lean_ctor_get(v_as_x27_1905_, 1);
lean_inc_ref(v_g_1903_);
lean_inc(v_head_1907_);
lean_inc(v_a_1904_);
v___x_1909_ = lean_apply_2(v_g_1903_, v_a_1904_, v_head_1907_);
v___x_1910_ = lean_array_push(v_b_1906_, v___x_1909_);
v_as_x27_1905_ = v_tail_1908_;
v_b_1906_ = v___x_1910_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg___boxed(lean_object* v_g_1912_, lean_object* v_a_1913_, lean_object* v_as_x27_1914_, lean_object* v_b_1915_){
_start:
{
lean_object* v_res_1916_; 
v_res_1916_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg(v_g_1912_, v_a_1913_, v_as_x27_1914_, v_b_1915_);
lean_dec(v_as_x27_1914_);
return v_res_1916_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg(lean_object* v_g_1917_, lean_object* v___x_1918_, lean_object* v_as_x27_1919_, lean_object* v_b_1920_){
_start:
{
if (lean_obj_tag(v_as_x27_1919_) == 0)
{
lean_dec_ref(v_g_1917_);
return v_b_1920_;
}
else
{
lean_object* v_head_1921_; lean_object* v_tail_1922_; lean_object* v___x_1923_; 
v_head_1921_ = lean_ctor_get(v_as_x27_1919_, 0);
v_tail_1922_ = lean_ctor_get(v_as_x27_1919_, 1);
lean_inc(v_head_1921_);
lean_inc_ref(v_g_1917_);
v___x_1923_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg(v_g_1917_, v_head_1921_, v___x_1918_, v_b_1920_);
v_as_x27_1919_ = v_tail_1922_;
v_b_1920_ = v___x_1923_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg___boxed(lean_object* v_g_1925_, lean_object* v___x_1926_, lean_object* v_as_x27_1927_, lean_object* v_b_1928_){
_start:
{
lean_object* v_res_1929_; 
v_res_1929_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg(v_g_1925_, v___x_1926_, v_as_x27_1927_, v_b_1928_);
lean_dec(v_as_x27_1927_);
lean_dec(v___x_1926_);
return v_res_1929_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(lean_object* v_n_1930_, lean_object* v_g_1931_){
_start:
{
lean_object* v___x_1932_; lean_object* v___x_1933_; lean_object* v___x_1934_; lean_object* v___x_1935_; 
v___x_1932_ = lean_nat_mul(v_n_1930_, v_n_1930_);
v___x_1933_ = lean_mk_empty_array_with_capacity(v___x_1932_);
lean_dec(v___x_1932_);
v___x_1934_ = l_List_finRange(v_n_1930_);
v___x_1935_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg(v_g_1931_, v___x_1934_, v___x_1934_, v___x_1933_);
lean_dec(v___x_1934_);
return v___x_1935_;
}
}
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1(double v___x_1936_, lean_object* v___x_1937_, lean_object* v_i_1938_){
_start:
{
lean_object* v___x_1939_; lean_object* v___x_1940_; double v___x_1941_; 
v___x_1939_ = lean_box_float(v___x_1936_);
v___x_1940_ = lean_array_get(v___x_1939_, v___x_1937_, v_i_1938_);
lean_dec(v___x_1939_);
v___x_1941_ = lean_unbox_float(v___x_1940_);
lean_dec(v___x_1940_);
return v___x_1941_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1___boxed(lean_object* v___x_1942_, lean_object* v___x_1943_, lean_object* v_i_1944_){
_start:
{
double v___x_6252__boxed_1945_; double v_res_1946_; lean_object* v_r_1947_; 
v___x_6252__boxed_1945_ = lean_unbox_float(v___x_1942_);
lean_dec_ref(v___x_1942_);
v_res_1946_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1(v___x_6252__boxed_1945_, v___x_1943_, v_i_1944_);
lean_dec(v_i_1944_);
lean_dec_ref(v___x_1943_);
v_r_1947_ = lean_box_float(v_res_1946_);
return v_r_1947_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0(lean_object* v_S_1948_, lean_object* v_n_1949_, lean_object* v_W_1950_, lean_object* v_H_1951_, lean_object* v_dl_1952_, lean_object* v_i_1953_, lean_object* v_p_1954_){
_start:
{
double v___x_1955_; lean_object* v___x_1956_; lean_object* v___x_1957_; double v___x_1958_; double v___x_1959_; double v___x_1960_; double v___x_1961_; double v___x_1962_; 
lean_inc_n(v_p_1954_, 2);
lean_inc_ref(v_H_1951_);
lean_inc_ref(v_W_1950_);
lean_inc_n(v_n_1949_, 2);
lean_inc(v_S_1948_);
v___x_1955_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(v_S_1948_, v_n_1949_, v_W_1950_, v_H_1951_, v_p_1954_);
v___x_1956_ = lean_box_float(v___x_1955_);
v___x_1957_ = lean_apply_2(v_dl_1952_, v_p_1954_, v___x_1956_);
v___x_1958_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3(v_S_1948_, v_n_1949_, v_W_1950_, v_H_1951_, v_p_1954_, v_i_1953_);
v___x_1959_ = lean_unbox_float(v___x_1957_);
lean_dec_ref(v___x_1957_);
v___x_1960_ = lean_float_mul(v___x_1959_, v___x_1958_);
v___x_1961_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_1949_);
v___x_1962_ = lean_float_mul(v___x_1960_, v___x_1961_);
return v___x_1962_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0___boxed(lean_object* v_S_1963_, lean_object* v_n_1964_, lean_object* v_W_1965_, lean_object* v_H_1966_, lean_object* v_dl_1967_, lean_object* v_i_1968_, lean_object* v_p_1969_){
_start:
{
double v_res_1970_; lean_object* v_r_1971_; 
v_res_1970_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0(v_S_1963_, v_n_1964_, v_W_1965_, v_H_1966_, v_dl_1967_, v_i_1968_, v_p_1969_);
v_r_1971_ = lean_box_float(v_res_1970_);
return v_r_1971_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27(lean_object* v_S_1972_, lean_object* v_n_1973_, lean_object* v_dl_1974_, lean_object* v_W_1975_, lean_object* v_H_1976_, lean_object* v_i_1977_){
_start:
{
lean_object* v___f_1978_; double v___x_1979_; 
lean_inc(v_S_1972_);
v___f_1978_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___lam__0___boxed), 7, 6);
lean_closure_set(v___f_1978_, 0, v_S_1972_);
lean_closure_set(v___f_1978_, 1, v_n_1973_);
lean_closure_set(v___f_1978_, 2, v_W_1975_);
lean_closure_set(v___f_1978_, 3, v_H_1976_);
lean_closure_set(v___f_1978_, 4, v_dl_1974_);
lean_closure_set(v___f_1978_, 5, v_i_1977_);
v___x_1979_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_S_1972_, v___f_1978_);
return v___x_1979_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27___boxed(lean_object* v_S_1980_, lean_object* v_n_1981_, lean_object* v_dl_1982_, lean_object* v_W_1983_, lean_object* v_H_1984_, lean_object* v_i_1985_){
_start:
{
double v_res_1986_; lean_object* v_r_1987_; 
v_res_1986_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27(v_S_1980_, v_n_1981_, v_dl_1982_, v_W_1983_, v_H_1984_, v_i_1985_);
v_r_1987_ = lean_box_float(v_res_1986_);
return v_r_1987_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4(lean_object* v_W_1988_, lean_object* v_n_1989_, double v_00_u03b7_1990_, lean_object* v_S_1991_, lean_object* v_dl_1992_, lean_object* v_H_1993_, lean_object* v_i_1994_){
_start:
{
lean_object* v_v_1995_; lean_object* v___x_1996_; double v___x_1997_; double v___x_1998_; double v___x_1999_; double v___x_2000_; double v___x_2001_; double v___x_2002_; 
v_v_1995_ = lean_ctor_get(v_W_1988_, 4);
lean_inc(v_v_1995_);
lean_inc(v_i_1994_);
v___x_1996_ = lean_apply_1(v_v_1995_, v_i_1994_);
lean_inc(v_n_1989_);
v___x_1997_ = lean_float_of_nat(v_n_1989_);
v___x_1998_ = lean_float_mul(v_00_u03b7_1990_, v___x_1997_);
v___x_1999_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggv___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__27(v_S_1991_, v_n_1989_, v_dl_1992_, v_W_1988_, v_H_1993_, v_i_1994_);
v___x_2000_ = lean_float_mul(v___x_1998_, v___x_1999_);
v___x_2001_ = lean_unbox_float(v___x_1996_);
lean_dec_ref(v___x_1996_);
v___x_2002_ = lean_float_sub(v___x_2001_, v___x_2000_);
return v___x_2002_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4___boxed(lean_object* v_W_2003_, lean_object* v_n_2004_, lean_object* v_00_u03b7_2005_, lean_object* v_S_2006_, lean_object* v_dl_2007_, lean_object* v_H_2008_, lean_object* v_i_2009_){
_start:
{
double v_00_u03b7_boxed_2010_; double v_res_2011_; lean_object* v_r_2012_; 
v_00_u03b7_boxed_2010_ = lean_unbox_float(v_00_u03b7_2005_);
lean_dec_ref(v_00_u03b7_2005_);
v_res_2011_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4(v_W_2003_, v_n_2004_, v_00_u03b7_boxed_2010_, v_S_2006_, v_dl_2007_, v_H_2008_, v_i_2009_);
v_r_2012_ = lean_box_float(v_res_2011_);
return v_r_2012_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0(lean_object* v_S_2013_, lean_object* v_n_2014_, lean_object* v_dl_2015_, lean_object* v_W_2016_, lean_object* v_H_2017_, lean_object* v_i_2018_, lean_object* v_j_2019_, lean_object* v_p_2020_){
_start:
{
double v___x_2021_; double v___x_2022_; double v___x_2023_; double v___x_2024_; double v___x_2025_; 
lean_inc(v_p_2020_);
lean_inc_ref(v_H_2017_);
lean_inc_ref(v_W_2016_);
lean_inc_n(v_n_2014_, 2);
lean_inc(v_S_2013_);
v___x_2021_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbY___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__10(v_S_2013_, v_n_2014_, v_dl_2015_, v_W_2016_, v_H_2017_, v_p_2020_, v_i_2018_);
v___x_2022_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5(v_S_2013_, v_n_2014_, v_W_2016_, v_H_2017_, v_p_2020_, v_j_2019_);
v___x_2023_ = lean_float_mul(v___x_2021_, v___x_2022_);
v___x_2024_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_2014_);
v___x_2025_ = lean_float_mul(v___x_2023_, v___x_2024_);
return v___x_2025_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0___boxed(lean_object* v_S_2026_, lean_object* v_n_2027_, lean_object* v_dl_2028_, lean_object* v_W_2029_, lean_object* v_H_2030_, lean_object* v_i_2031_, lean_object* v_j_2032_, lean_object* v_p_2033_){
_start:
{
double v_res_2034_; lean_object* v_r_2035_; 
v_res_2034_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0(v_S_2026_, v_n_2027_, v_dl_2028_, v_W_2029_, v_H_2030_, v_i_2031_, v_j_2032_, v_p_2033_);
v_r_2035_ = lean_box_float(v_res_2034_);
return v_r_2035_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26(lean_object* v_S_2036_, lean_object* v_n_2037_, lean_object* v_dl_2038_, lean_object* v_W_2039_, lean_object* v_H_2040_, lean_object* v_i_2041_, lean_object* v_j_2042_){
_start:
{
lean_object* v___f_2043_; double v___x_2044_; 
lean_inc(v_S_2036_);
v___f_2043_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___lam__0___boxed), 8, 7);
lean_closure_set(v___f_2043_, 0, v_S_2036_);
lean_closure_set(v___f_2043_, 1, v_n_2037_);
lean_closure_set(v___f_2043_, 2, v_dl_2038_);
lean_closure_set(v___f_2043_, 3, v_W_2039_);
lean_closure_set(v___f_2043_, 4, v_H_2040_);
lean_closure_set(v___f_2043_, 5, v_i_2041_);
lean_closure_set(v___f_2043_, 6, v_j_2042_);
v___x_2044_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_S_2036_, v___f_2043_);
return v___x_2044_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26___boxed(lean_object* v_S_2045_, lean_object* v_n_2046_, lean_object* v_dl_2047_, lean_object* v_W_2048_, lean_object* v_H_2049_, lean_object* v_i_2050_, lean_object* v_j_2051_){
_start:
{
double v_res_2052_; lean_object* v_r_2053_; 
v_res_2052_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26(v_S_2045_, v_n_2046_, v_dl_2047_, v_W_2048_, v_H_2049_, v_i_2050_, v_j_2051_);
v_r_2053_ = lean_box_float(v_res_2052_);
return v_r_2053_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3(lean_object* v_W_2054_, lean_object* v_n_2055_, double v_00_u03b7_2056_, lean_object* v_S_2057_, lean_object* v_dl_2058_, lean_object* v_H_2059_, lean_object* v_i_2060_, lean_object* v_j_2061_){
_start:
{
lean_object* v_WO_2062_; lean_object* v___x_2063_; double v___x_2064_; double v___x_2065_; double v___x_2066_; double v___x_2067_; double v___x_2068_; double v___x_2069_; 
v_WO_2062_ = lean_ctor_get(v_W_2054_, 3);
lean_inc(v_WO_2062_);
lean_inc(v_j_2061_);
lean_inc(v_i_2060_);
v___x_2063_ = lean_apply_2(v_WO_2062_, v_i_2060_, v_j_2061_);
lean_inc(v_n_2055_);
v___x_2064_ = lean_float_of_nat(v_n_2055_);
v___x_2065_ = lean_float_mul(v_00_u03b7_2056_, v___x_2064_);
v___x_2066_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWO___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__26(v_S_2057_, v_n_2055_, v_dl_2058_, v_W_2054_, v_H_2059_, v_i_2060_, v_j_2061_);
v___x_2067_ = lean_float_mul(v___x_2065_, v___x_2066_);
v___x_2068_ = lean_unbox_float(v___x_2063_);
lean_dec_ref(v___x_2063_);
v___x_2069_ = lean_float_sub(v___x_2068_, v___x_2067_);
return v___x_2069_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3___boxed(lean_object* v_W_2070_, lean_object* v_n_2071_, lean_object* v_00_u03b7_2072_, lean_object* v_S_2073_, lean_object* v_dl_2074_, lean_object* v_H_2075_, lean_object* v_i_2076_, lean_object* v_j_2077_){
_start:
{
double v_00_u03b7_boxed_2078_; double v_res_2079_; lean_object* v_r_2080_; 
v_00_u03b7_boxed_2078_ = lean_unbox_float(v_00_u03b7_2072_);
lean_dec_ref(v_00_u03b7_2072_);
v_res_2079_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3(v_W_2070_, v_n_2071_, v_00_u03b7_boxed_2078_, v_S_2073_, v_dl_2074_, v_H_2075_, v_i_2076_, v_j_2077_);
v_r_2080_ = lean_box_float(v_res_2079_);
return v_r_2080_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0(lean_object* v_dP_2081_, lean_object* v_T_2082_, lean_object* v_q_2083_, lean_object* v_s_2084_, lean_object* v_j_2085_){
_start:
{
lean_object* v___x_2086_; double v___x_2087_; double v___x_2088_; double v___x_2089_; 
lean_inc(v_j_2085_);
v___x_2086_ = lean_apply_1(v_dP_2081_, v_j_2085_);
v___x_2087_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(v_T_2082_, v_q_2083_, v_s_2084_, v_j_2085_);
v___x_2088_ = lean_unbox_float(v___x_2086_);
lean_dec_ref(v___x_2086_);
v___x_2089_ = lean_float_mul(v___x_2088_, v___x_2087_);
return v___x_2089_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0___boxed(lean_object* v_dP_2090_, lean_object* v_T_2091_, lean_object* v_q_2092_, lean_object* v_s_2093_, lean_object* v_j_2094_){
_start:
{
double v_res_2095_; lean_object* v_r_2096_; 
v_res_2095_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0(v_dP_2090_, v_T_2091_, v_q_2092_, v_s_2093_, v_j_2094_);
v_r_2096_ = lean_box_float(v_res_2095_);
return v_r_2096_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51(lean_object* v_T_2097_, lean_object* v_q_2098_, lean_object* v_s_2099_, lean_object* v_dP_2100_, lean_object* v_k_2101_){
_start:
{
lean_object* v___f_2102_; double v___x_2103_; lean_object* v___x_2104_; double v___x_2105_; double v___x_2106_; double v___x_2107_; double v___x_2108_; 
lean_inc_ref(v_s_2099_);
lean_inc(v_q_2098_);
lean_inc_n(v_T_2097_, 2);
lean_inc_ref(v_dP_2100_);
v___f_2102_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___lam__0___boxed), 5, 4);
lean_closure_set(v___f_2102_, 0, v_dP_2100_);
lean_closure_set(v___f_2102_, 1, v_T_2097_);
lean_closure_set(v___f_2102_, 2, v_q_2098_);
lean_closure_set(v___f_2102_, 3, v_s_2099_);
lean_inc(v_k_2101_);
v___x_2103_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18(v_T_2097_, v_q_2098_, v_s_2099_, v_k_2101_);
v___x_2104_ = lean_apply_1(v_dP_2100_, v_k_2101_);
v___x_2105_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_T_2097_, v___f_2102_);
v___x_2106_ = lean_unbox_float(v___x_2104_);
lean_dec_ref(v___x_2104_);
v___x_2107_ = lean_float_sub(v___x_2106_, v___x_2105_);
v___x_2108_ = lean_float_mul(v___x_2103_, v___x_2107_);
return v___x_2108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51___boxed(lean_object* v_T_2109_, lean_object* v_q_2110_, lean_object* v_s_2111_, lean_object* v_dP_2112_, lean_object* v_k_2113_){
_start:
{
double v_res_2114_; lean_object* v_r_2115_; 
v_res_2114_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51(v_T_2109_, v_q_2110_, v_s_2111_, v_dP_2112_, v_k_2113_);
v_r_2115_ = lean_box_float(v_res_2114_);
return v_r_2115_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47(lean_object* v_T_2116_, lean_object* v_s_2117_, lean_object* v_dP_2118_, lean_object* v_q_2119_, lean_object* v_a_2120_){
_start:
{
lean_object* v___x_2121_; lean_object* v___x_2122_; double v___x_2123_; 
lean_inc_n(v_q_2119_, 2);
v___x_2121_ = lean_apply_1(v_s_2117_, v_q_2119_);
v___x_2122_ = lean_apply_1(v_dP_2118_, v_q_2119_);
v___x_2123_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___at___00TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47_spec__51(v_T_2116_, v_q_2119_, v___x_2121_, v___x_2122_, v_a_2120_);
return v___x_2123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47___boxed(lean_object* v_T_2124_, lean_object* v_s_2125_, lean_object* v_dP_2126_, lean_object* v_q_2127_, lean_object* v_a_2128_){
_start:
{
double v_res_2129_; lean_object* v_r_2130_; 
v_res_2129_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47(v_T_2124_, v_s_2125_, v_dP_2126_, v_q_2127_, v_a_2128_);
v_r_2130_ = lean_box_float(v_res_2129_);
return v_r_2130_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1(lean_object* v_S_2131_, lean_object* v_n_2132_, lean_object* v_dl_2133_, lean_object* v_W_2134_, lean_object* v_H_2135_, lean_object* v___y_2136_, lean_object* v___y_2137_){
_start:
{
double v___x_2138_; 
v___x_2138_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3(v_S_2131_, v_n_2132_, v_dl_2133_, v_W_2134_, v_H_2135_, v___y_2136_, v___y_2137_);
return v___x_2138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1___boxed(lean_object* v_S_2139_, lean_object* v_n_2140_, lean_object* v_dl_2141_, lean_object* v_W_2142_, lean_object* v_H_2143_, lean_object* v___y_2144_, lean_object* v___y_2145_){
_start:
{
double v_res_2146_; lean_object* v_r_2147_; 
v_res_2146_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1(v_S_2139_, v_n_2140_, v_dl_2141_, v_W_2142_, v_H_2143_, v___y_2144_, v___y_2145_);
v_r_2147_ = lean_box_float(v_res_2146_);
return v_r_2147_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38(lean_object* v_S_2148_, lean_object* v_n_2149_, lean_object* v_dl_2150_, lean_object* v_W_2151_, lean_object* v_H_2152_, lean_object* v_a_2153_, lean_object* v_a_2154_){
_start:
{
lean_object* v___f_2155_; lean_object* v___f_2156_; double v___x_2157_; 
lean_inc_ref(v_H_2152_);
lean_inc_ref(v_W_2151_);
lean_inc(v_n_2149_);
lean_inc_n(v_S_2148_, 2);
v___f_2155_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5___lam__0___boxed), 6, 4);
lean_closure_set(v___f_2155_, 0, v_S_2148_);
lean_closure_set(v___f_2155_, 1, v_n_2149_);
lean_closure_set(v___f_2155_, 2, v_W_2151_);
lean_closure_set(v___f_2155_, 3, v_H_2152_);
v___f_2156_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___lam__1___boxed), 7, 5);
lean_closure_set(v___f_2156_, 0, v_S_2148_);
lean_closure_set(v___f_2156_, 1, v_n_2149_);
lean_closure_set(v___f_2156_, 2, v_dl_2150_);
lean_closure_set(v___f_2156_, 3, v_W_2151_);
lean_closure_set(v___f_2156_, 4, v_H_2152_);
v___x_2157_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___at___00TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38_spec__47(v_S_2148_, v___f_2155_, v___f_2156_, v_a_2153_, v_a_2154_);
return v___x_2157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38___boxed(lean_object* v_S_2158_, lean_object* v_n_2159_, lean_object* v_dl_2160_, lean_object* v_W_2161_, lean_object* v_H_2162_, lean_object* v_a_2163_, lean_object* v_a_2164_){
_start:
{
double v_res_2165_; lean_object* v_r_2166_; 
v_res_2165_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38(v_S_2158_, v_n_2159_, v_dl_2160_, v_W_2161_, v_H_2162_, v_a_2163_, v_a_2164_);
v_r_2166_ = lean_box_float(v_res_2165_);
return v_r_2166_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0(lean_object* v_S_2167_, lean_object* v_n_2168_, lean_object* v_dl_2169_, lean_object* v_W_2170_, lean_object* v_H_2171_, lean_object* v___y_2172_, lean_object* v___y_2173_){
_start:
{
double v___x_2174_; 
v___x_2174_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbSc___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__38(v_S_2167_, v_n_2168_, v_dl_2169_, v_W_2170_, v_H_2171_, v___y_2172_, v___y_2173_);
return v___x_2174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0___boxed(lean_object* v_S_2175_, lean_object* v_n_2176_, lean_object* v_dl_2177_, lean_object* v_W_2178_, lean_object* v_H_2179_, lean_object* v___y_2180_, lean_object* v___y_2181_){
_start:
{
double v_res_2182_; lean_object* v_r_2183_; 
v_res_2182_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0(v_S_2175_, v_n_2176_, v_dl_2177_, v_W_2178_, v_H_2179_, v___y_2180_, v___y_2181_);
v_r_2183_ = lean_box_float(v_res_2182_);
return v_r_2183_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0(lean_object* v_dS_2184_, lean_object* v_q_2185_, double v_factor_2186_, lean_object* v_b_2187_, lean_object* v_c_2188_, lean_object* v_k_2189_){
_start:
{
lean_object* v___x_2190_; double v___x_2191_; double v___x_2192_; lean_object* v___x_2193_; double v___x_2194_; double v___x_2195_; 
lean_inc(v_k_2189_);
v___x_2190_ = lean_apply_2(v_dS_2184_, v_q_2185_, v_k_2189_);
v___x_2191_ = lean_unbox_float(v___x_2190_);
lean_dec_ref(v___x_2190_);
v___x_2192_ = lean_float_mul(v___x_2191_, v_factor_2186_);
v___x_2193_ = lean_apply_2(v_b_2187_, v_k_2189_, v_c_2188_);
v___x_2194_ = lean_unbox_float(v___x_2193_);
lean_dec_ref(v___x_2193_);
v___x_2195_ = lean_float_mul(v___x_2192_, v___x_2194_);
return v___x_2195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0___boxed(lean_object* v_dS_2196_, lean_object* v_q_2197_, lean_object* v_factor_2198_, lean_object* v_b_2199_, lean_object* v_c_2200_, lean_object* v_k_2201_){
_start:
{
double v_factor_boxed_2202_; double v_res_2203_; lean_object* v_r_2204_; 
v_factor_boxed_2202_ = lean_unbox_float(v_factor_2198_);
lean_dec_ref(v_factor_2198_);
v_res_2203_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0(v_dS_2196_, v_q_2197_, v_factor_boxed_2202_, v_b_2199_, v_c_2200_, v_k_2201_);
v_r_2204_ = lean_box_float(v_res_2203_);
return v_r_2204_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg(lean_object* v_Tk_2205_, double v_factor_2206_, lean_object* v_dS_2207_, lean_object* v_b_2208_, lean_object* v_q_2209_, lean_object* v_c_2210_){
_start:
{
lean_object* v___x_2211_; lean_object* v___f_2212_; double v___x_2213_; 
v___x_2211_ = lean_box_float(v_factor_2206_);
v___f_2212_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_2212_, 0, v_dS_2207_);
lean_closure_set(v___f_2212_, 1, v_q_2209_);
lean_closure_set(v___f_2212_, 2, v___x_2211_);
lean_closure_set(v___f_2212_, 3, v_b_2208_);
lean_closure_set(v___f_2212_, 4, v_c_2210_);
v___x_2213_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_Tk_2205_, v___f_2212_);
return v___x_2213_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg___boxed(lean_object* v_Tk_2214_, lean_object* v_factor_2215_, lean_object* v_dS_2216_, lean_object* v_b_2217_, lean_object* v_q_2218_, lean_object* v_c_2219_){
_start:
{
double v_factor_boxed_2220_; double v_res_2221_; lean_object* v_r_2222_; 
v_factor_boxed_2220_ = lean_unbox_float(v_factor_2215_);
lean_dec_ref(v_factor_2215_);
v_res_2221_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg(v_Tk_2214_, v_factor_boxed_2220_, v_dS_2216_, v_b_2217_, v_q_2218_, v_c_2219_);
v_r_2222_ = lean_box_float(v_res_2221_);
return v_r_2222_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31(lean_object* v_S_2223_, lean_object* v_n_2224_, lean_object* v_dl_2225_, lean_object* v_W_2226_, lean_object* v_H_2227_, lean_object* v_a_2228_, lean_object* v_a_2229_){
_start:
{
lean_object* v___f_2230_; lean_object* v___f_2231_; double v___x_2232_; double v___x_2233_; 
lean_inc_ref(v_H_2227_);
lean_inc_ref(v_W_2226_);
lean_inc_n(v_n_2224_, 2);
lean_inc(v_S_2223_);
v___f_2230_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0___boxed), 7, 5);
lean_closure_set(v___f_2230_, 0, v_S_2223_);
lean_closure_set(v___f_2230_, 1, v_n_2224_);
lean_closure_set(v___f_2230_, 2, v_dl_2225_);
lean_closure_set(v___f_2230_, 3, v_W_2226_);
lean_closure_set(v___f_2230_, 4, v_H_2227_);
v___f_2231_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__1___boxed), 5, 3);
lean_closure_set(v___f_2231_, 0, v_n_2224_);
lean_closure_set(v___f_2231_, 1, v_W_2226_);
lean_closure_set(v___f_2231_, 2, v_H_2227_);
v___x_2232_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_2224_);
v___x_2233_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg(v_S_2223_, v___x_2232_, v___f_2230_, v___f_2231_, v_a_2228_, v_a_2229_);
return v___x_2233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___boxed(lean_object* v_S_2234_, lean_object* v_n_2235_, lean_object* v_dl_2236_, lean_object* v_W_2237_, lean_object* v_H_2238_, lean_object* v_a_2239_, lean_object* v_a_2240_){
_start:
{
double v_res_2241_; lean_object* v_r_2242_; 
v_res_2241_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31(v_S_2234_, v_n_2235_, v_dl_2236_, v_W_2237_, v_H_2238_, v_a_2239_, v_a_2240_);
v_r_2242_ = lean_box_float(v_res_2241_);
return v_r_2242_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0(lean_object* v_S_2243_, lean_object* v_n_2244_, lean_object* v_dl_2245_, lean_object* v_W_2246_, lean_object* v_H_2247_, lean_object* v_i_2248_, lean_object* v_j_2249_, lean_object* v_p_2250_){
_start:
{
double v___x_2251_; lean_object* v___x_2252_; double v___x_2253_; double v___x_2254_; double v___x_2255_; double v___x_2256_; 
lean_inc(v_p_2250_);
lean_inc_ref(v_H_2247_);
lean_inc(v_n_2244_);
v___x_2251_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31(v_S_2243_, v_n_2244_, v_dl_2245_, v_W_2246_, v_H_2247_, v_p_2250_, v_i_2248_);
v___x_2252_ = lean_apply_2(v_H_2247_, v_p_2250_, v_j_2249_);
v___x_2253_ = lean_unbox_float(v___x_2252_);
lean_dec_ref(v___x_2252_);
v___x_2254_ = lean_float_mul(v___x_2251_, v___x_2253_);
v___x_2255_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_2244_);
v___x_2256_ = lean_float_mul(v___x_2254_, v___x_2255_);
return v___x_2256_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0___boxed(lean_object* v_S_2257_, lean_object* v_n_2258_, lean_object* v_dl_2259_, lean_object* v_W_2260_, lean_object* v_H_2261_, lean_object* v_i_2262_, lean_object* v_j_2263_, lean_object* v_p_2264_){
_start:
{
double v_res_2265_; lean_object* v_r_2266_; 
v_res_2265_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0(v_S_2257_, v_n_2258_, v_dl_2259_, v_W_2260_, v_H_2261_, v_i_2262_, v_j_2263_, v_p_2264_);
v_r_2266_ = lean_box_float(v_res_2265_);
return v_r_2266_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23(lean_object* v_S_2267_, lean_object* v_n_2268_, lean_object* v_dl_2269_, lean_object* v_W_2270_, lean_object* v_H_2271_, lean_object* v_i_2272_, lean_object* v_j_2273_){
_start:
{
lean_object* v___f_2274_; double v___x_2275_; 
lean_inc(v_S_2267_);
v___f_2274_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___lam__0___boxed), 8, 7);
lean_closure_set(v___f_2274_, 0, v_S_2267_);
lean_closure_set(v___f_2274_, 1, v_n_2268_);
lean_closure_set(v___f_2274_, 2, v_dl_2269_);
lean_closure_set(v___f_2274_, 3, v_W_2270_);
lean_closure_set(v___f_2274_, 4, v_H_2271_);
lean_closure_set(v___f_2274_, 5, v_i_2272_);
lean_closure_set(v___f_2274_, 6, v_j_2273_);
v___x_2275_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_S_2267_, v___f_2274_);
return v___x_2275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23___boxed(lean_object* v_S_2276_, lean_object* v_n_2277_, lean_object* v_dl_2278_, lean_object* v_W_2279_, lean_object* v_H_2280_, lean_object* v_i_2281_, lean_object* v_j_2282_){
_start:
{
double v_res_2283_; lean_object* v_r_2284_; 
v_res_2283_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23(v_S_2276_, v_n_2277_, v_dl_2278_, v_W_2279_, v_H_2280_, v_i_2281_, v_j_2282_);
v_r_2284_ = lean_box_float(v_res_2283_);
return v_r_2284_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0(lean_object* v_W_2285_, lean_object* v_n_2286_, double v_00_u03b7_2287_, lean_object* v_S_2288_, lean_object* v_dl_2289_, lean_object* v_H_2290_, lean_object* v_i_2291_, lean_object* v_j_2292_){
_start:
{
lean_object* v_WQ_2293_; lean_object* v___x_2294_; double v___x_2295_; double v___x_2296_; double v___x_2297_; double v___x_2298_; double v___x_2299_; double v___x_2300_; 
v_WQ_2293_ = lean_ctor_get(v_W_2285_, 0);
lean_inc(v_WQ_2293_);
lean_inc(v_j_2292_);
lean_inc(v_i_2291_);
v___x_2294_ = lean_apply_2(v_WQ_2293_, v_i_2291_, v_j_2292_);
lean_inc(v_n_2286_);
v___x_2295_ = lean_float_of_nat(v_n_2286_);
v___x_2296_ = lean_float_mul(v_00_u03b7_2287_, v___x_2295_);
v___x_2297_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23(v_S_2288_, v_n_2286_, v_dl_2289_, v_W_2285_, v_H_2290_, v_i_2291_, v_j_2292_);
v___x_2298_ = lean_float_mul(v___x_2296_, v___x_2297_);
v___x_2299_ = lean_unbox_float(v___x_2294_);
lean_dec_ref(v___x_2294_);
v___x_2300_ = lean_float_sub(v___x_2299_, v___x_2298_);
return v___x_2300_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0___boxed(lean_object* v_W_2301_, lean_object* v_n_2302_, lean_object* v_00_u03b7_2303_, lean_object* v_S_2304_, lean_object* v_dl_2305_, lean_object* v_H_2306_, lean_object* v_i_2307_, lean_object* v_j_2308_){
_start:
{
double v_00_u03b7_boxed_2309_; double v_res_2310_; lean_object* v_r_2311_; 
v_00_u03b7_boxed_2309_ = lean_unbox_float(v_00_u03b7_2303_);
lean_dec_ref(v_00_u03b7_2303_);
v_res_2310_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0(v_W_2301_, v_n_2302_, v_00_u03b7_boxed_2309_, v_S_2304_, v_dl_2305_, v_H_2306_, v_i_2307_, v_j_2308_);
v_r_2311_ = lean_box_float(v_res_2310_);
return v_r_2311_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0(lean_object* v_g_2312_, lean_object* v_c_2313_, lean_object* v_p_2314_, lean_object* v_k_2315_, lean_object* v_q_2316_){
_start:
{
lean_object* v___x_2317_; lean_object* v___x_2318_; double v___x_2319_; double v___x_2320_; double v___x_2321_; 
lean_inc(v_q_2316_);
v___x_2317_ = lean_apply_2(v_g_2312_, v_q_2316_, v_c_2313_);
v___x_2318_ = lean_apply_2(v_p_2314_, v_q_2316_, v_k_2315_);
v___x_2319_ = lean_unbox_float(v___x_2317_);
lean_dec_ref(v___x_2317_);
v___x_2320_ = lean_unbox_float(v___x_2318_);
lean_dec_ref(v___x_2318_);
v___x_2321_ = lean_float_mul(v___x_2319_, v___x_2320_);
return v___x_2321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0___boxed(lean_object* v_g_2322_, lean_object* v_c_2323_, lean_object* v_p_2324_, lean_object* v_k_2325_, lean_object* v_q_2326_){
_start:
{
double v_res_2327_; lean_object* v_r_2328_; 
v_res_2327_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0(v_g_2322_, v_c_2323_, v_p_2324_, v_k_2325_, v_q_2326_);
v_r_2328_ = lean_box_float(v_res_2327_);
return v_r_2328_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg(lean_object* v_Tq_2329_, lean_object* v_p_2330_, lean_object* v_g_2331_, lean_object* v_k_2332_, lean_object* v_c_2333_){
_start:
{
lean_object* v___f_2334_; double v___x_2335_; 
v___f_2334_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_2334_, 0, v_g_2331_);
lean_closure_set(v___f_2334_, 1, v_c_2333_);
lean_closure_set(v___f_2334_, 2, v_p_2330_);
lean_closure_set(v___f_2334_, 3, v_k_2332_);
v___x_2335_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_Tq_2329_, v___f_2334_);
return v___x_2335_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg___boxed(lean_object* v_Tq_2336_, lean_object* v_p_2337_, lean_object* v_g_2338_, lean_object* v_k_2339_, lean_object* v_c_2340_){
_start:
{
double v_res_2341_; lean_object* v_r_2342_; 
v_res_2341_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg(v_Tq_2336_, v_p_2337_, v_g_2338_, v_k_2339_, v_c_2340_);
v_r_2342_ = lean_box_float(v_res_2341_);
return v_r_2342_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35(lean_object* v_S_2343_, lean_object* v_n_2344_, lean_object* v_dl_2345_, lean_object* v_W_2346_, lean_object* v_H_2347_, lean_object* v_a_2348_, lean_object* v_a_2349_){
_start:
{
lean_object* v___f_2350_; lean_object* v___f_2351_; double v___x_2352_; 
lean_inc_ref(v_H_2347_);
lean_inc_ref(v_W_2346_);
lean_inc(v_n_2344_);
lean_inc_n(v_S_2343_, 2);
v___f_2350_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5___lam__0___boxed), 6, 4);
lean_closure_set(v___f_2350_, 0, v_S_2343_);
lean_closure_set(v___f_2350_, 1, v_n_2344_);
lean_closure_set(v___f_2350_, 2, v_W_2346_);
lean_closure_set(v___f_2350_, 3, v_H_2347_);
v___f_2351_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3___lam__0___boxed), 7, 5);
lean_closure_set(v___f_2351_, 0, v_S_2343_);
lean_closure_set(v___f_2351_, 1, v_n_2344_);
lean_closure_set(v___f_2351_, 2, v_dl_2345_);
lean_closure_set(v___f_2351_, 3, v_W_2346_);
lean_closure_set(v___f_2351_, 4, v_H_2347_);
v___x_2352_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg(v_S_2343_, v___f_2350_, v___f_2351_, v_a_2348_, v_a_2349_);
return v___x_2352_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35___boxed(lean_object* v_S_2353_, lean_object* v_n_2354_, lean_object* v_dl_2355_, lean_object* v_W_2356_, lean_object* v_H_2357_, lean_object* v_a_2358_, lean_object* v_a_2359_){
_start:
{
double v_res_2360_; lean_object* v_r_2361_; 
v_res_2360_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35(v_S_2353_, v_n_2354_, v_dl_2355_, v_W_2356_, v_H_2357_, v_a_2358_, v_a_2359_);
v_r_2361_ = lean_box_float(v_res_2360_);
return v_r_2361_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0(lean_object* v_S_2362_, lean_object* v_n_2363_, lean_object* v_dl_2364_, lean_object* v_W_2365_, lean_object* v_H_2366_, lean_object* v_i_2367_, lean_object* v_j_2368_, lean_object* v_p_2369_){
_start:
{
double v___x_2370_; lean_object* v___x_2371_; double v___x_2372_; double v___x_2373_; double v___x_2374_; double v___x_2375_; 
lean_inc(v_p_2369_);
lean_inc_ref(v_H_2366_);
lean_inc(v_n_2363_);
v___x_2370_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35(v_S_2362_, v_n_2363_, v_dl_2364_, v_W_2365_, v_H_2366_, v_p_2369_, v_i_2367_);
v___x_2371_ = lean_apply_2(v_H_2366_, v_p_2369_, v_j_2368_);
v___x_2372_ = lean_unbox_float(v___x_2371_);
lean_dec_ref(v___x_2371_);
v___x_2373_ = lean_float_mul(v___x_2370_, v___x_2372_);
v___x_2374_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_2363_);
v___x_2375_ = lean_float_mul(v___x_2373_, v___x_2374_);
return v___x_2375_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0___boxed(lean_object* v_S_2376_, lean_object* v_n_2377_, lean_object* v_dl_2378_, lean_object* v_W_2379_, lean_object* v_H_2380_, lean_object* v_i_2381_, lean_object* v_j_2382_, lean_object* v_p_2383_){
_start:
{
double v_res_2384_; lean_object* v_r_2385_; 
v_res_2384_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0(v_S_2376_, v_n_2377_, v_dl_2378_, v_W_2379_, v_H_2380_, v_i_2381_, v_j_2382_, v_p_2383_);
v_r_2385_ = lean_box_float(v_res_2384_);
return v_r_2385_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25(lean_object* v_S_2386_, lean_object* v_n_2387_, lean_object* v_dl_2388_, lean_object* v_W_2389_, lean_object* v_H_2390_, lean_object* v_i_2391_, lean_object* v_j_2392_){
_start:
{
lean_object* v___f_2393_; double v___x_2394_; 
lean_inc(v_S_2386_);
v___f_2393_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___lam__0___boxed), 8, 7);
lean_closure_set(v___f_2393_, 0, v_S_2386_);
lean_closure_set(v___f_2393_, 1, v_n_2387_);
lean_closure_set(v___f_2393_, 2, v_dl_2388_);
lean_closure_set(v___f_2393_, 3, v_W_2389_);
lean_closure_set(v___f_2393_, 4, v_H_2390_);
lean_closure_set(v___f_2393_, 5, v_i_2391_);
lean_closure_set(v___f_2393_, 6, v_j_2392_);
v___x_2394_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_S_2386_, v___f_2393_);
return v___x_2394_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25___boxed(lean_object* v_S_2395_, lean_object* v_n_2396_, lean_object* v_dl_2397_, lean_object* v_W_2398_, lean_object* v_H_2399_, lean_object* v_i_2400_, lean_object* v_j_2401_){
_start:
{
double v_res_2402_; lean_object* v_r_2403_; 
v_res_2402_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25(v_S_2395_, v_n_2396_, v_dl_2397_, v_W_2398_, v_H_2399_, v_i_2400_, v_j_2401_);
v_r_2403_ = lean_box_float(v_res_2402_);
return v_r_2403_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2(lean_object* v_W_2404_, lean_object* v_n_2405_, double v_00_u03b7_2406_, lean_object* v_S_2407_, lean_object* v_dl_2408_, lean_object* v_H_2409_, lean_object* v_i_2410_, lean_object* v_j_2411_){
_start:
{
lean_object* v_WV_2412_; lean_object* v___x_2413_; double v___x_2414_; double v___x_2415_; double v___x_2416_; double v___x_2417_; double v___x_2418_; double v___x_2419_; 
v_WV_2412_ = lean_ctor_get(v_W_2404_, 2);
lean_inc(v_WV_2412_);
lean_inc(v_j_2411_);
lean_inc(v_i_2410_);
v___x_2413_ = lean_apply_2(v_WV_2412_, v_i_2410_, v_j_2411_);
lean_inc(v_n_2405_);
v___x_2414_ = lean_float_of_nat(v_n_2405_);
v___x_2415_ = lean_float_mul(v_00_u03b7_2406_, v___x_2414_);
v___x_2416_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25(v_S_2407_, v_n_2405_, v_dl_2408_, v_W_2404_, v_H_2409_, v_i_2410_, v_j_2411_);
v___x_2417_ = lean_float_mul(v___x_2415_, v___x_2416_);
v___x_2418_ = lean_unbox_float(v___x_2413_);
lean_dec_ref(v___x_2413_);
v___x_2419_ = lean_float_sub(v___x_2418_, v___x_2417_);
return v___x_2419_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2___boxed(lean_object* v_W_2420_, lean_object* v_n_2421_, lean_object* v_00_u03b7_2422_, lean_object* v_S_2423_, lean_object* v_dl_2424_, lean_object* v_H_2425_, lean_object* v_i_2426_, lean_object* v_j_2427_){
_start:
{
double v_00_u03b7_boxed_2428_; double v_res_2429_; lean_object* v_r_2430_; 
v_00_u03b7_boxed_2428_ = lean_unbox_float(v_00_u03b7_2422_);
lean_dec_ref(v_00_u03b7_2422_);
v_res_2429_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2(v_W_2420_, v_n_2421_, v_00_u03b7_boxed_2428_, v_S_2423_, v_dl_2424_, v_H_2425_, v_i_2426_, v_j_2427_);
v_r_2430_ = lean_box_float(v_res_2429_);
return v_r_2430_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0(lean_object* v_dS_2431_, lean_object* v_k_2432_, double v_factor_2433_, lean_object* v_a_2434_, lean_object* v_c_2435_, lean_object* v_q_2436_){
_start:
{
lean_object* v___x_2437_; double v___x_2438_; double v___x_2439_; lean_object* v___x_2440_; double v___x_2441_; double v___x_2442_; 
lean_inc(v_q_2436_);
v___x_2437_ = lean_apply_2(v_dS_2431_, v_q_2436_, v_k_2432_);
v___x_2438_ = lean_unbox_float(v___x_2437_);
lean_dec_ref(v___x_2437_);
v___x_2439_ = lean_float_mul(v___x_2438_, v_factor_2433_);
v___x_2440_ = lean_apply_2(v_a_2434_, v_q_2436_, v_c_2435_);
v___x_2441_ = lean_unbox_float(v___x_2440_);
lean_dec_ref(v___x_2440_);
v___x_2442_ = lean_float_mul(v___x_2439_, v___x_2441_);
return v___x_2442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0___boxed(lean_object* v_dS_2443_, lean_object* v_k_2444_, lean_object* v_factor_2445_, lean_object* v_a_2446_, lean_object* v_c_2447_, lean_object* v_q_2448_){
_start:
{
double v_factor_boxed_2449_; double v_res_2450_; lean_object* v_r_2451_; 
v_factor_boxed_2449_ = lean_unbox_float(v_factor_2445_);
lean_dec_ref(v_factor_2445_);
v_res_2450_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0(v_dS_2443_, v_k_2444_, v_factor_boxed_2449_, v_a_2446_, v_c_2447_, v_q_2448_);
v_r_2451_ = lean_box_float(v_res_2450_);
return v_r_2451_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg(lean_object* v_Tq_2452_, double v_factor_2453_, lean_object* v_dS_2454_, lean_object* v_a_2455_, lean_object* v_k_2456_, lean_object* v_c_2457_){
_start:
{
lean_object* v___x_2458_; lean_object* v___f_2459_; double v___x_2460_; 
v___x_2458_ = lean_box_float(v_factor_2453_);
v___f_2459_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_2459_, 0, v_dS_2454_);
lean_closure_set(v___f_2459_, 1, v_k_2456_);
lean_closure_set(v___f_2459_, 2, v___x_2458_);
lean_closure_set(v___f_2459_, 3, v_a_2455_);
lean_closure_set(v___f_2459_, 4, v_c_2457_);
v___x_2460_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_Tq_2452_, v___f_2459_);
return v___x_2460_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg___boxed(lean_object* v_Tq_2461_, lean_object* v_factor_2462_, lean_object* v_dS_2463_, lean_object* v_a_2464_, lean_object* v_k_2465_, lean_object* v_c_2466_){
_start:
{
double v_factor_boxed_2467_; double v_res_2468_; lean_object* v_r_2469_; 
v_factor_boxed_2467_ = lean_unbox_float(v_factor_2462_);
lean_dec_ref(v_factor_2462_);
v_res_2468_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg(v_Tq_2461_, v_factor_boxed_2467_, v_dS_2463_, v_a_2464_, v_k_2465_, v_c_2466_);
v_r_2469_ = lean_box_float(v_res_2468_);
return v_r_2469_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33(lean_object* v_S_2470_, lean_object* v_n_2471_, lean_object* v_dl_2472_, lean_object* v_W_2473_, lean_object* v_H_2474_, lean_object* v_a_2475_, lean_object* v_a_2476_){
_start:
{
lean_object* v___f_2477_; lean_object* v___f_2478_; double v___x_2479_; double v___x_2480_; 
lean_inc_ref(v_H_2474_);
lean_inc_ref(v_W_2473_);
lean_inc_n(v_n_2471_, 2);
lean_inc(v_S_2470_);
v___f_2477_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31___lam__0___boxed), 7, 5);
lean_closure_set(v___f_2477_, 0, v_S_2470_);
lean_closure_set(v___f_2477_, 1, v_n_2471_);
lean_closure_set(v___f_2477_, 2, v_dl_2472_);
lean_closure_set(v___f_2477_, 3, v_W_2473_);
lean_closure_set(v___f_2477_, 4, v_H_2474_);
v___f_2478_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7___lam__0___boxed), 5, 3);
lean_closure_set(v___f_2478_, 0, v_n_2471_);
lean_closure_set(v___f_2478_, 1, v_W_2473_);
lean_closure_set(v___f_2478_, 2, v_H_2474_);
v___x_2479_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_invn___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__2(v_n_2471_);
v___x_2480_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg(v_S_2470_, v___x_2479_, v___f_2477_, v___f_2478_, v_a_2475_, v_a_2476_);
return v___x_2480_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33___boxed(lean_object* v_S_2481_, lean_object* v_n_2482_, lean_object* v_dl_2483_, lean_object* v_W_2484_, lean_object* v_H_2485_, lean_object* v_a_2486_, lean_object* v_a_2487_){
_start:
{
double v_res_2488_; lean_object* v_r_2489_; 
v_res_2488_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33(v_S_2481_, v_n_2482_, v_dl_2483_, v_W_2484_, v_H_2485_, v_a_2486_, v_a_2487_);
v_r_2489_ = lean_box_float(v_res_2488_);
return v_r_2489_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0(lean_object* v_S_2490_, lean_object* v_n_2491_, lean_object* v_dl_2492_, lean_object* v_W_2493_, lean_object* v_H_2494_, lean_object* v_i_2495_, lean_object* v_j_2496_, lean_object* v_p_2497_){
_start:
{
double v___x_2498_; lean_object* v___x_2499_; double v___x_2500_; double v___x_2501_; double v___x_2502_; double v___x_2503_; 
lean_inc(v_p_2497_);
lean_inc_ref(v_H_2494_);
lean_inc(v_n_2491_);
v___x_2498_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33(v_S_2490_, v_n_2491_, v_dl_2492_, v_W_2493_, v_H_2494_, v_p_2497_, v_i_2495_);
v___x_2499_ = lean_apply_2(v_H_2494_, v_p_2497_, v_j_2496_);
v___x_2500_ = lean_unbox_float(v___x_2499_);
lean_dec_ref(v___x_2499_);
v___x_2501_ = lean_float_mul(v___x_2498_, v___x_2500_);
v___x_2502_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_isq___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__4(v_n_2491_);
v___x_2503_ = lean_float_mul(v___x_2501_, v___x_2502_);
return v___x_2503_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0___boxed(lean_object* v_S_2504_, lean_object* v_n_2505_, lean_object* v_dl_2506_, lean_object* v_W_2507_, lean_object* v_H_2508_, lean_object* v_i_2509_, lean_object* v_j_2510_, lean_object* v_p_2511_){
_start:
{
double v_res_2512_; lean_object* v_r_2513_; 
v_res_2512_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0(v_S_2504_, v_n_2505_, v_dl_2506_, v_W_2507_, v_H_2508_, v_i_2509_, v_j_2510_, v_p_2511_);
v_r_2513_ = lean_box_float(v_res_2512_);
return v_r_2513_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24(lean_object* v_S_2514_, lean_object* v_n_2515_, lean_object* v_dl_2516_, lean_object* v_W_2517_, lean_object* v_H_2518_, lean_object* v_i_2519_, lean_object* v_j_2520_){
_start:
{
lean_object* v___f_2521_; double v___x_2522_; 
lean_inc(v_S_2514_);
v___f_2521_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___lam__0___boxed), 8, 7);
lean_closure_set(v___f_2521_, 0, v_S_2514_);
lean_closure_set(v___f_2521_, 1, v_n_2515_);
lean_closure_set(v___f_2521_, 2, v_dl_2516_);
lean_closure_set(v___f_2521_, 3, v_W_2517_);
lean_closure_set(v___f_2521_, 4, v_H_2518_);
lean_closure_set(v___f_2521_, 5, v_i_2519_);
lean_closure_set(v___f_2521_, 6, v_j_2520_);
v___x_2522_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8_spec__14(v_S_2514_, v___f_2521_);
return v___x_2522_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24___boxed(lean_object* v_S_2523_, lean_object* v_n_2524_, lean_object* v_dl_2525_, lean_object* v_W_2526_, lean_object* v_H_2527_, lean_object* v_i_2528_, lean_object* v_j_2529_){
_start:
{
double v_res_2530_; lean_object* v_r_2531_; 
v_res_2530_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24(v_S_2523_, v_n_2524_, v_dl_2525_, v_W_2526_, v_H_2527_, v_i_2528_, v_j_2529_);
v_r_2531_ = lean_box_float(v_res_2530_);
return v_r_2531_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1(lean_object* v_W_2532_, lean_object* v_n_2533_, double v_00_u03b7_2534_, lean_object* v_S_2535_, lean_object* v_dl_2536_, lean_object* v_H_2537_, lean_object* v_i_2538_, lean_object* v_j_2539_){
_start:
{
lean_object* v_WK_2540_; lean_object* v___x_2541_; double v___x_2542_; double v___x_2543_; double v___x_2544_; double v___x_2545_; double v___x_2546_; double v___x_2547_; 
v_WK_2540_ = lean_ctor_get(v_W_2532_, 1);
lean_inc(v_WK_2540_);
lean_inc(v_j_2539_);
lean_inc(v_i_2538_);
v___x_2541_ = lean_apply_2(v_WK_2540_, v_i_2538_, v_j_2539_);
lean_inc(v_n_2533_);
v___x_2542_ = lean_float_of_nat(v_n_2533_);
v___x_2543_ = lean_float_mul(v_00_u03b7_2534_, v___x_2542_);
v___x_2544_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24(v_S_2535_, v_n_2533_, v_dl_2536_, v_W_2532_, v_H_2537_, v_i_2538_, v_j_2539_);
v___x_2545_ = lean_float_mul(v___x_2543_, v___x_2544_);
v___x_2546_ = lean_unbox_float(v___x_2541_);
lean_dec_ref(v___x_2541_);
v___x_2547_ = lean_float_sub(v___x_2546_, v___x_2545_);
return v___x_2547_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1___boxed(lean_object* v_W_2548_, lean_object* v_n_2549_, lean_object* v_00_u03b7_2550_, lean_object* v_S_2551_, lean_object* v_dl_2552_, lean_object* v_H_2553_, lean_object* v_i_2554_, lean_object* v_j_2555_){
_start:
{
double v_00_u03b7_boxed_2556_; double v_res_2557_; lean_object* v_r_2558_; 
v_00_u03b7_boxed_2556_ = lean_unbox_float(v_00_u03b7_2550_);
lean_dec_ref(v_00_u03b7_2550_);
v_res_2557_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1(v_W_2548_, v_n_2549_, v_00_u03b7_boxed_2556_, v_S_2551_, v_dl_2552_, v_H_2553_, v_i_2554_, v_j_2555_);
v_r_2558_ = lean_box_float(v_res_2557_);
return v_r_2558_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13(lean_object* v_S_2559_, lean_object* v_n_2560_, lean_object* v_dl_2561_, double v_00_u03b7_2562_, lean_object* v_W_2563_, lean_object* v_H_2564_){
_start:
{
lean_object* v___x_2565_; lean_object* v___f_2566_; lean_object* v___x_2567_; lean_object* v___f_2568_; lean_object* v___x_2569_; lean_object* v___f_2570_; lean_object* v___x_2571_; lean_object* v___f_2572_; lean_object* v___x_2573_; lean_object* v___f_2574_; lean_object* v___x_2575_; 
v___x_2565_ = lean_box_float(v_00_u03b7_2562_);
lean_inc_ref_n(v_H_2564_, 4);
lean_inc_ref_n(v_dl_2561_, 4);
lean_inc_n(v_S_2559_, 4);
lean_inc_n(v_n_2560_, 4);
lean_inc_ref_n(v_W_2563_, 4);
v___f_2566_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__0___boxed), 8, 6);
lean_closure_set(v___f_2566_, 0, v_W_2563_);
lean_closure_set(v___f_2566_, 1, v_n_2560_);
lean_closure_set(v___f_2566_, 2, v___x_2565_);
lean_closure_set(v___f_2566_, 3, v_S_2559_);
lean_closure_set(v___f_2566_, 4, v_dl_2561_);
lean_closure_set(v___f_2566_, 5, v_H_2564_);
v___x_2567_ = lean_box_float(v_00_u03b7_2562_);
v___f_2568_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__1___boxed), 8, 6);
lean_closure_set(v___f_2568_, 0, v_W_2563_);
lean_closure_set(v___f_2568_, 1, v_n_2560_);
lean_closure_set(v___f_2568_, 2, v___x_2567_);
lean_closure_set(v___f_2568_, 3, v_S_2559_);
lean_closure_set(v___f_2568_, 4, v_dl_2561_);
lean_closure_set(v___f_2568_, 5, v_H_2564_);
v___x_2569_ = lean_box_float(v_00_u03b7_2562_);
v___f_2570_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__2___boxed), 8, 6);
lean_closure_set(v___f_2570_, 0, v_W_2563_);
lean_closure_set(v___f_2570_, 1, v_n_2560_);
lean_closure_set(v___f_2570_, 2, v___x_2569_);
lean_closure_set(v___f_2570_, 3, v_S_2559_);
lean_closure_set(v___f_2570_, 4, v_dl_2561_);
lean_closure_set(v___f_2570_, 5, v_H_2564_);
v___x_2571_ = lean_box_float(v_00_u03b7_2562_);
v___f_2572_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__3___boxed), 8, 6);
lean_closure_set(v___f_2572_, 0, v_W_2563_);
lean_closure_set(v___f_2572_, 1, v_n_2560_);
lean_closure_set(v___f_2572_, 2, v___x_2571_);
lean_closure_set(v___f_2572_, 3, v_S_2559_);
lean_closure_set(v___f_2572_, 4, v_dl_2561_);
lean_closure_set(v___f_2572_, 5, v_H_2564_);
v___x_2573_ = lean_box_float(v_00_u03b7_2562_);
v___f_2574_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___lam__4___boxed), 7, 6);
lean_closure_set(v___f_2574_, 0, v_W_2563_);
lean_closure_set(v___f_2574_, 1, v_n_2560_);
lean_closure_set(v___f_2574_, 2, v___x_2573_);
lean_closure_set(v___f_2574_, 3, v_S_2559_);
lean_closure_set(v___f_2574_, 4, v_dl_2561_);
lean_closure_set(v___f_2574_, 5, v_H_2564_);
v___x_2575_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_2575_, 0, v___f_2566_);
lean_ctor_set(v___x_2575_, 1, v___f_2568_);
lean_ctor_set(v___x_2575_, 2, v___f_2570_);
lean_ctor_set(v___x_2575_, 3, v___f_2572_);
lean_ctor_set(v___x_2575_, 4, v___f_2574_);
return v___x_2575_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13___boxed(lean_object* v_S_2576_, lean_object* v_n_2577_, lean_object* v_dl_2578_, lean_object* v_00_u03b7_2579_, lean_object* v_W_2580_, lean_object* v_H_2581_){
_start:
{
double v_00_u03b7_boxed_2582_; lean_object* v_res_2583_; 
v_00_u03b7_boxed_2582_ = lean_unbox_float(v_00_u03b7_2579_);
lean_dec_ref(v_00_u03b7_2579_);
v_res_2583_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13(v_S_2576_, v_n_2577_, v_dl_2578_, v_00_u03b7_boxed_2582_, v_W_2580_, v_H_2581_);
return v_res_2583_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(lean_object* v_S_2584_, lean_object* v_n_2585_, lean_object* v___x_2586_, lean_object* v_H_2587_, lean_object* v_as_x27_2588_, lean_object* v_b_2589_){
_start:
{
if (lean_obj_tag(v_as_x27_2588_) == 0)
{
lean_dec_ref(v_H_2587_);
lean_dec_ref(v___x_2586_);
lean_dec(v_n_2585_);
lean_dec(v_S_2584_);
return v_b_2589_;
}
else
{
lean_object* v_head_2590_; lean_object* v_tail_2591_; lean_object* v___x_2592_; lean_object* v_tok_2593_; double v___x_2594_; lean_object* v___x_2595_; lean_object* v___x_2596_; 
v_head_2590_ = lean_ctor_get(v_as_x27_2588_, 0);
v_tail_2591_ = lean_ctor_get(v_as_x27_2588_, 1);
v___x_2592_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_2587_);
lean_inc_n(v_n_2585_, 2);
v_tok_2593_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_2593_, 0, v_n_2585_);
lean_closure_set(v_tok_2593_, 1, v___x_2592_);
lean_closure_set(v_tok_2593_, 2, v_H_2587_);
lean_inc(v_head_2590_);
lean_inc_ref(v___x_2586_);
lean_inc(v_S_2584_);
v___x_2594_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2(v_S_2584_, v_n_2585_, v___x_2586_, v_tok_2593_, v_head_2590_);
v___x_2595_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_fromF(v___x_2594_);
v___x_2596_ = lean_array_push(v_b_2589_, v___x_2595_);
v_as_x27_2588_ = v_tail_2591_;
v_b_2589_ = v___x_2596_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg___boxed(lean_object* v_S_2598_, lean_object* v_n_2599_, lean_object* v___x_2600_, lean_object* v_H_2601_, lean_object* v_as_x27_2602_, lean_object* v_b_2603_){
_start:
{
lean_object* v_res_2604_; 
v_res_2604_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(v_S_2598_, v_n_2599_, v___x_2600_, v_H_2601_, v_as_x27_2602_, v_b_2603_);
lean_dec(v_as_x27_2602_);
return v_res_2604_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14(lean_object* v___x_2605_, size_t v_sz_2606_, size_t v_i_2607_, lean_object* v_bs_2608_){
_start:
{
uint8_t v___x_2609_; 
v___x_2609_ = lean_usize_dec_lt(v_i_2607_, v_sz_2606_);
if (v___x_2609_ == 0)
{
lean_dec_ref(v___x_2605_);
return v_bs_2608_;
}
else
{
lean_object* v_v_2610_; lean_object* v___x_2611_; lean_object* v_bs_x27_2612_; lean_object* v___x_2613_; size_t v___x_2614_; size_t v___x_2615_; lean_object* v___x_2616_; 
v_v_2610_ = lean_array_uget(v_bs_2608_, v_i_2607_);
v___x_2611_ = lean_unsigned_to_nat(0u);
v_bs_x27_2612_ = lean_array_uset(v_bs_2608_, v_i_2607_, v___x_2611_);
lean_inc_ref(v___x_2605_);
v___x_2613_ = lean_apply_1(v___x_2605_, v_v_2610_);
v___x_2614_ = ((size_t)1ULL);
v___x_2615_ = lean_usize_add(v_i_2607_, v___x_2614_);
v___x_2616_ = lean_array_uset(v_bs_x27_2612_, v_i_2607_, v___x_2613_);
v_i_2607_ = v___x_2615_;
v_bs_2608_ = v___x_2616_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14___boxed(lean_object* v___x_2618_, lean_object* v_sz_2619_, lean_object* v_i_2620_, lean_object* v_bs_2621_){
_start:
{
size_t v_sz_boxed_2622_; size_t v_i_boxed_2623_; lean_object* v_res_2624_; 
v_sz_boxed_2622_ = lean_unbox_usize(v_sz_2619_);
lean_dec(v_sz_2619_);
v_i_boxed_2623_ = lean_unbox_usize(v_i_2620_);
lean_dec(v_i_2620_);
v_res_2624_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14(v___x_2618_, v_sz_boxed_2622_, v_i_boxed_2623_, v_bs_2621_);
return v_res_2624_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg(lean_object* v_S_2628_, lean_object* v_T_2629_, lean_object* v_n_2630_, lean_object* v_H_2631_, lean_object* v_y_2632_, double v_eta_2633_, lean_object* v_range_2634_, lean_object* v_b_2635_, lean_object* v_i_2636_){
_start:
{
lean_object* v_stop_2637_; lean_object* v_step_2638_; lean_object* v_a_2640_; uint8_t v___x_2643_; 
v_stop_2637_ = lean_ctor_get(v_range_2634_, 1);
v_step_2638_ = lean_ctor_get(v_range_2634_, 2);
v___x_2643_ = lean_nat_dec_lt(v_i_2636_, v_stop_2637_);
if (v___x_2643_ == 0)
{
lean_dec(v_i_2636_);
lean_dec_ref(v_y_2632_);
lean_dec_ref(v_H_2631_);
lean_dec(v_n_2630_);
lean_dec(v_S_2628_);
return v_b_2635_;
}
else
{
lean_object* v_fst_2644_; lean_object* v_snd_2645_; lean_object* v___x_2647_; uint8_t v_isShared_2648_; uint8_t v_isSharedCheck_2702_; 
v_fst_2644_ = lean_ctor_get(v_b_2635_, 0);
v_snd_2645_ = lean_ctor_get(v_b_2635_, 1);
v_isSharedCheck_2702_ = !lean_is_exclusive(v_b_2635_);
if (v_isSharedCheck_2702_ == 0)
{
v___x_2647_ = v_b_2635_;
v_isShared_2648_ = v_isSharedCheck_2702_;
goto v_resetjp_2646_;
}
else
{
lean_inc(v_snd_2645_);
lean_inc(v_fst_2644_);
lean_dec(v_b_2635_);
v___x_2647_ = lean_box(0);
v_isShared_2648_ = v_isSharedCheck_2702_;
goto v_resetjp_2646_;
}
v_resetjp_2646_:
{
lean_object* v_out_2649_; lean_object* v___x_2650_; uint8_t v___x_2651_; lean_object* v___x_2652_; lean_object* v___x_2653_; lean_object* v___x_2654_; lean_object* v___x_2655_; lean_object* v___x_2656_; lean_object* v___x_2657_; lean_object* v___x_2658_; lean_object* v___x_2659_; 
v_out_2649_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0));
lean_inc_n(v_S_2628_, 4);
v___x_2650_ = l_List_finRange(v_S_2628_);
v___x_2651_ = lean_nat_dec_lt(v_i_2636_, v_T_2629_);
lean_inc_ref_n(v_H_2631_, 4);
lean_inc_n(v_fst_2644_, 4);
lean_inc_n(v_n_2630_, 4);
v___x_2652_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(v_S_2628_, v_n_2630_, v_fst_2644_, v_H_2631_, v___x_2650_, v_out_2649_);
v___x_2653_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(v_S_2628_, v_n_2630_, v_fst_2644_, v_H_2631_, v___x_2650_, v___x_2650_, v___x_2652_);
v___x_2654_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(v_S_2628_, v_n_2630_, v_fst_2644_, v_H_2631_, v___x_2650_, v___x_2650_, v___x_2653_);
lean_inc_ref(v_y_2632_);
v___x_2655_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(v_S_2628_, v_n_2630_, v_y_2632_, v_fst_2644_, v_H_2631_, v___x_2650_, v___x_2650_, v___x_2654_);
lean_dec(v___x_2650_);
v___x_2656_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1));
v___x_2657_ = lean_array_to_list(v___x_2655_);
v___x_2658_ = l_String_intercalate(v___x_2656_, v___x_2657_);
v___x_2659_ = lean_array_push(v_snd_2645_, v___x_2658_);
if (v___x_2651_ == 0)
{
lean_object* v___x_2661_; 
if (v_isShared_2648_ == 0)
{
lean_ctor_set(v___x_2647_, 1, v___x_2659_);
v___x_2661_ = v___x_2647_;
goto v_reusejp_2660_;
}
else
{
lean_object* v_reuseFailAlloc_2662_; 
v_reuseFailAlloc_2662_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2662_, 0, v_fst_2644_);
lean_ctor_set(v_reuseFailAlloc_2662_, 1, v___x_2659_);
v___x_2661_ = v_reuseFailAlloc_2662_;
goto v_reusejp_2660_;
}
v_reusejp_2660_:
{
v_a_2640_ = v___x_2661_;
goto v___jp_2639_;
}
}
else
{
lean_object* v___x_2663_; lean_object* v_tok_2664_; lean_object* v___x_2665_; lean_object* v_dl_2666_; lean_object* v___x_2667_; lean_object* v_WQ_2668_; lean_object* v_WK_2669_; lean_object* v_WV_2670_; lean_object* v_WO_2671_; lean_object* v_v_2672_; lean_object* v___x_2674_; uint8_t v_isShared_2675_; uint8_t v_isSharedCheck_2701_; 
v___x_2663_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_2631_);
lean_inc_n(v_n_2630_, 2);
v_tok_2664_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_2664_, 0, v_n_2630_);
lean_closure_set(v_tok_2664_, 1, v___x_2663_);
lean_closure_set(v_tok_2664_, 2, v_H_2631_);
v___x_2665_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_y_2632_);
v_dl_2666_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1___boxed), 4, 2);
lean_closure_set(v_dl_2666_, 0, v___x_2665_);
lean_closure_set(v_dl_2666_, 1, v_y_2632_);
lean_inc(v_S_2628_);
v___x_2667_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13(v_S_2628_, v_n_2630_, v_dl_2666_, v_eta_2633_, v_fst_2644_, v_tok_2664_);
v_WQ_2668_ = lean_ctor_get(v___x_2667_, 0);
v_WK_2669_ = lean_ctor_get(v___x_2667_, 1);
v_WV_2670_ = lean_ctor_get(v___x_2667_, 2);
v_WO_2671_ = lean_ctor_get(v___x_2667_, 3);
v_v_2672_ = lean_ctor_get(v___x_2667_, 4);
v_isSharedCheck_2701_ = !lean_is_exclusive(v___x_2667_);
if (v_isSharedCheck_2701_ == 0)
{
v___x_2674_ = v___x_2667_;
v_isShared_2675_ = v_isSharedCheck_2701_;
goto v_resetjp_2673_;
}
else
{
lean_inc(v_v_2672_);
lean_inc(v_WO_2671_);
lean_inc(v_WV_2670_);
lean_inc(v_WK_2669_);
lean_inc(v_WQ_2668_);
lean_dec(v___x_2667_);
v___x_2674_ = lean_box(0);
v_isShared_2675_ = v_isSharedCheck_2701_;
goto v_resetjp_2673_;
}
v_resetjp_2673_:
{
lean_object* v___x_2676_; lean_object* v___x_2677_; lean_object* v___x_2678_; lean_object* v___x_2679_; lean_object* v___x_2680_; lean_object* v___x_2681_; size_t v_sz_2682_; size_t v___x_2683_; lean_object* v___x_2684_; lean_object* v___x_2685_; lean_object* v___f_2686_; lean_object* v___x_2687_; lean_object* v___x_2688_; lean_object* v___x_2689_; lean_object* v___x_2690_; lean_object* v___x_2691_; lean_object* v___x_2692_; lean_object* v___x_2693_; lean_object* v___x_2694_; lean_object* v___x_2696_; 
lean_inc_n(v_n_2630_, 9);
v___x_2676_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2630_, v_WQ_2668_);
v___x_2677_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2630_, v_WK_2669_);
v___x_2678_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2630_, v_WV_2670_);
v___x_2679_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2630_, v_WO_2671_);
v___x_2680_ = l_List_finRange(v_n_2630_);
v___x_2681_ = lean_array_mk(v___x_2680_);
v_sz_2682_ = lean_array_size(v___x_2681_);
v___x_2683_ = ((size_t)0ULL);
v___x_2684_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14(v_v_2672_, v_sz_2682_, v___x_2683_, v___x_2681_);
v___x_2685_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___f_2686_ = lean_alloc_closure((void*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_2686_, 0, v___x_2685_);
lean_closure_set(v___f_2686_, 1, v___x_2684_);
v___x_2687_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2688_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2688_, 0, v_n_2630_);
lean_closure_set(v___x_2688_, 1, v___x_2687_);
lean_closure_set(v___x_2688_, 2, v___x_2676_);
v___x_2689_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2690_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2690_, 0, v_n_2630_);
lean_closure_set(v___x_2690_, 1, v___x_2689_);
lean_closure_set(v___x_2690_, 2, v___x_2677_);
v___x_2691_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2692_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2692_, 0, v_n_2630_);
lean_closure_set(v___x_2692_, 1, v___x_2691_);
lean_closure_set(v___x_2692_, 2, v___x_2678_);
v___x_2693_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2694_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2694_, 0, v_n_2630_);
lean_closure_set(v___x_2694_, 1, v___x_2693_);
lean_closure_set(v___x_2694_, 2, v___x_2679_);
if (v_isShared_2675_ == 0)
{
lean_ctor_set(v___x_2674_, 4, v___f_2686_);
lean_ctor_set(v___x_2674_, 3, v___x_2694_);
lean_ctor_set(v___x_2674_, 2, v___x_2692_);
lean_ctor_set(v___x_2674_, 1, v___x_2690_);
lean_ctor_set(v___x_2674_, 0, v___x_2688_);
v___x_2696_ = v___x_2674_;
goto v_reusejp_2695_;
}
else
{
lean_object* v_reuseFailAlloc_2700_; 
v_reuseFailAlloc_2700_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_2700_, 0, v___x_2688_);
lean_ctor_set(v_reuseFailAlloc_2700_, 1, v___x_2690_);
lean_ctor_set(v_reuseFailAlloc_2700_, 2, v___x_2692_);
lean_ctor_set(v_reuseFailAlloc_2700_, 3, v___x_2694_);
lean_ctor_set(v_reuseFailAlloc_2700_, 4, v___f_2686_);
v___x_2696_ = v_reuseFailAlloc_2700_;
goto v_reusejp_2695_;
}
v_reusejp_2695_:
{
lean_object* v___x_2698_; 
if (v_isShared_2648_ == 0)
{
lean_ctor_set(v___x_2647_, 1, v___x_2659_);
lean_ctor_set(v___x_2647_, 0, v___x_2696_);
v___x_2698_ = v___x_2647_;
goto v_reusejp_2697_;
}
else
{
lean_object* v_reuseFailAlloc_2699_; 
v_reuseFailAlloc_2699_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2699_, 0, v___x_2696_);
lean_ctor_set(v_reuseFailAlloc_2699_, 1, v___x_2659_);
v___x_2698_ = v_reuseFailAlloc_2699_;
goto v_reusejp_2697_;
}
v_reusejp_2697_:
{
v_a_2640_ = v___x_2698_;
goto v___jp_2639_;
}
}
}
}
}
}
v___jp_2639_:
{
lean_object* v___x_2641_; 
v___x_2641_ = lean_nat_add(v_i_2636_, v_step_2638_);
lean_dec(v_i_2636_);
v_b_2635_ = v_a_2640_;
v_i_2636_ = v___x_2641_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___boxed(lean_object* v_S_2703_, lean_object* v_T_2704_, lean_object* v_n_2705_, lean_object* v_H_2706_, lean_object* v_y_2707_, lean_object* v_eta_2708_, lean_object* v_range_2709_, lean_object* v_b_2710_, lean_object* v_i_2711_){
_start:
{
double v_eta_boxed_2712_; lean_object* v_res_2713_; 
v_eta_boxed_2712_ = lean_unbox_float(v_eta_2708_);
lean_dec_ref(v_eta_2708_);
v_res_2713_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg(v_S_2703_, v_T_2704_, v_n_2705_, v_H_2706_, v_y_2707_, v_eta_boxed_2712_, v_range_2709_, v_b_2710_, v_i_2711_);
lean_dec_ref(v_range_2709_);
lean_dec(v_T_2704_);
return v_res_2713_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg(lean_object* v_S_2714_, lean_object* v_n_2715_, lean_object* v_H_2716_, lean_object* v_y_2717_, lean_object* v_T_2718_, double v_eta_2719_, lean_object* v_range_2720_, lean_object* v_b_2721_, lean_object* v_i_2722_){
_start:
{
lean_object* v_stop_2723_; lean_object* v_step_2724_; lean_object* v_a_2726_; uint8_t v___x_2729_; 
v_stop_2723_ = lean_ctor_get(v_range_2720_, 1);
v_step_2724_ = lean_ctor_get(v_range_2720_, 2);
v___x_2729_ = lean_nat_dec_lt(v_i_2722_, v_stop_2723_);
if (v___x_2729_ == 0)
{
lean_dec_ref(v_y_2717_);
lean_dec_ref(v_H_2716_);
lean_dec(v_n_2715_);
lean_dec(v_S_2714_);
return v_b_2721_;
}
else
{
lean_object* v_fst_2730_; lean_object* v_snd_2731_; lean_object* v___x_2733_; uint8_t v_isShared_2734_; uint8_t v_isSharedCheck_2788_; 
v_fst_2730_ = lean_ctor_get(v_b_2721_, 0);
v_snd_2731_ = lean_ctor_get(v_b_2721_, 1);
v_isSharedCheck_2788_ = !lean_is_exclusive(v_b_2721_);
if (v_isSharedCheck_2788_ == 0)
{
v___x_2733_ = v_b_2721_;
v_isShared_2734_ = v_isSharedCheck_2788_;
goto v_resetjp_2732_;
}
else
{
lean_inc(v_snd_2731_);
lean_inc(v_fst_2730_);
lean_dec(v_b_2721_);
v___x_2733_ = lean_box(0);
v_isShared_2734_ = v_isSharedCheck_2788_;
goto v_resetjp_2732_;
}
v_resetjp_2732_:
{
lean_object* v_out_2735_; lean_object* v___x_2736_; uint8_t v___x_2737_; lean_object* v___x_2738_; lean_object* v___x_2739_; lean_object* v___x_2740_; lean_object* v___x_2741_; lean_object* v___x_2742_; lean_object* v___x_2743_; lean_object* v___x_2744_; lean_object* v___x_2745_; 
v_out_2735_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0));
lean_inc_n(v_S_2714_, 4);
v___x_2736_ = l_List_finRange(v_S_2714_);
v___x_2737_ = lean_nat_dec_lt(v_i_2722_, v_T_2718_);
lean_inc_ref_n(v_H_2716_, 4);
lean_inc_n(v_fst_2730_, 4);
lean_inc_n(v_n_2715_, 4);
v___x_2738_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(v_S_2714_, v_n_2715_, v_fst_2730_, v_H_2716_, v___x_2736_, v_out_2735_);
v___x_2739_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(v_S_2714_, v_n_2715_, v_fst_2730_, v_H_2716_, v___x_2736_, v___x_2736_, v___x_2738_);
v___x_2740_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(v_S_2714_, v_n_2715_, v_fst_2730_, v_H_2716_, v___x_2736_, v___x_2736_, v___x_2739_);
lean_inc_ref(v_y_2717_);
v___x_2741_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(v_S_2714_, v_n_2715_, v_y_2717_, v_fst_2730_, v_H_2716_, v___x_2736_, v___x_2736_, v___x_2740_);
lean_dec(v___x_2736_);
v___x_2742_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1));
v___x_2743_ = lean_array_to_list(v___x_2741_);
v___x_2744_ = l_String_intercalate(v___x_2742_, v___x_2743_);
v___x_2745_ = lean_array_push(v_snd_2731_, v___x_2744_);
if (v___x_2737_ == 0)
{
lean_object* v___x_2747_; 
if (v_isShared_2734_ == 0)
{
lean_ctor_set(v___x_2733_, 1, v___x_2745_);
v___x_2747_ = v___x_2733_;
goto v_reusejp_2746_;
}
else
{
lean_object* v_reuseFailAlloc_2748_; 
v_reuseFailAlloc_2748_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2748_, 0, v_fst_2730_);
lean_ctor_set(v_reuseFailAlloc_2748_, 1, v___x_2745_);
v___x_2747_ = v_reuseFailAlloc_2748_;
goto v_reusejp_2746_;
}
v_reusejp_2746_:
{
v_a_2726_ = v___x_2747_;
goto v___jp_2725_;
}
}
else
{
lean_object* v___x_2749_; lean_object* v_dl_2750_; lean_object* v___x_2751_; lean_object* v_tok_2752_; lean_object* v___x_2753_; lean_object* v_WQ_2754_; lean_object* v_WK_2755_; lean_object* v_WV_2756_; lean_object* v_WO_2757_; lean_object* v_v_2758_; lean_object* v___x_2760_; uint8_t v_isShared_2761_; uint8_t v_isSharedCheck_2787_; 
v___x_2749_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_y_2717_);
v_dl_2750_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__1___boxed), 4, 2);
lean_closure_set(v_dl_2750_, 0, v___x_2749_);
lean_closure_set(v_dl_2750_, 1, v_y_2717_);
v___x_2751_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_ref(v_H_2716_);
lean_inc_n(v_n_2715_, 2);
v_tok_2752_ = lean_alloc_closure((void*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg___lam__0___boxed), 5, 3);
lean_closure_set(v_tok_2752_, 0, v_n_2715_);
lean_closure_set(v_tok_2752_, 1, v___x_2751_);
lean_closure_set(v_tok_2752_, 2, v_H_2716_);
lean_inc(v_S_2714_);
v___x_2753_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13(v_S_2714_, v_n_2715_, v_dl_2750_, v_eta_2719_, v_fst_2730_, v_tok_2752_);
v_WQ_2754_ = lean_ctor_get(v___x_2753_, 0);
v_WK_2755_ = lean_ctor_get(v___x_2753_, 1);
v_WV_2756_ = lean_ctor_get(v___x_2753_, 2);
v_WO_2757_ = lean_ctor_get(v___x_2753_, 3);
v_v_2758_ = lean_ctor_get(v___x_2753_, 4);
v_isSharedCheck_2787_ = !lean_is_exclusive(v___x_2753_);
if (v_isSharedCheck_2787_ == 0)
{
v___x_2760_ = v___x_2753_;
v_isShared_2761_ = v_isSharedCheck_2787_;
goto v_resetjp_2759_;
}
else
{
lean_inc(v_v_2758_);
lean_inc(v_WO_2757_);
lean_inc(v_WV_2756_);
lean_inc(v_WK_2755_);
lean_inc(v_WQ_2754_);
lean_dec(v___x_2753_);
v___x_2760_ = lean_box(0);
v_isShared_2761_ = v_isSharedCheck_2787_;
goto v_resetjp_2759_;
}
v_resetjp_2759_:
{
lean_object* v___x_2762_; lean_object* v___x_2763_; lean_object* v___x_2764_; lean_object* v___x_2765_; lean_object* v___x_2766_; lean_object* v___x_2767_; size_t v_sz_2768_; size_t v___x_2769_; lean_object* v___x_2770_; lean_object* v___x_2771_; lean_object* v___f_2772_; lean_object* v___x_2773_; lean_object* v___x_2774_; lean_object* v___x_2775_; lean_object* v___x_2776_; lean_object* v___x_2777_; lean_object* v___x_2778_; lean_object* v___x_2779_; lean_object* v___x_2780_; lean_object* v___x_2782_; 
lean_inc_n(v_n_2715_, 9);
v___x_2762_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2715_, v_WQ_2754_);
v___x_2763_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2715_, v_WK_2755_);
v___x_2764_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2715_, v_WV_2756_);
v___x_2765_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__2(v_n_2715_, v_WO_2757_);
v___x_2766_ = l_List_finRange(v_n_2715_);
v___x_2767_ = lean_array_mk(v___x_2766_);
v_sz_2768_ = lean_array_size(v___x_2767_);
v___x_2769_ = ((size_t)0ULL);
v___x_2770_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__14(v_v_2758_, v_sz_2768_, v___x_2769_, v___x_2767_);
v___x_2771_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___f_2772_ = lean_alloc_closure((void*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_2772_, 0, v___x_2771_);
lean_closure_set(v___f_2772_, 1, v___x_2770_);
v___x_2773_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2774_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2774_, 0, v_n_2715_);
lean_closure_set(v___x_2774_, 1, v___x_2773_);
lean_closure_set(v___x_2774_, 2, v___x_2762_);
v___x_2775_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2776_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2776_, 0, v_n_2715_);
lean_closure_set(v___x_2776_, 1, v___x_2775_);
lean_closure_set(v___x_2776_, 2, v___x_2763_);
v___x_2777_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2778_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2778_, 0, v_n_2715_);
lean_closure_set(v___x_2778_, 1, v___x_2777_);
lean_closure_set(v___x_2778_, 2, v___x_2764_);
v___x_2779_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2780_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2780_, 0, v_n_2715_);
lean_closure_set(v___x_2780_, 1, v___x_2779_);
lean_closure_set(v___x_2780_, 2, v___x_2765_);
if (v_isShared_2761_ == 0)
{
lean_ctor_set(v___x_2760_, 4, v___f_2772_);
lean_ctor_set(v___x_2760_, 3, v___x_2780_);
lean_ctor_set(v___x_2760_, 2, v___x_2778_);
lean_ctor_set(v___x_2760_, 1, v___x_2776_);
lean_ctor_set(v___x_2760_, 0, v___x_2774_);
v___x_2782_ = v___x_2760_;
goto v_reusejp_2781_;
}
else
{
lean_object* v_reuseFailAlloc_2786_; 
v_reuseFailAlloc_2786_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_2786_, 0, v___x_2774_);
lean_ctor_set(v_reuseFailAlloc_2786_, 1, v___x_2776_);
lean_ctor_set(v_reuseFailAlloc_2786_, 2, v___x_2778_);
lean_ctor_set(v_reuseFailAlloc_2786_, 3, v___x_2780_);
lean_ctor_set(v_reuseFailAlloc_2786_, 4, v___f_2772_);
v___x_2782_ = v_reuseFailAlloc_2786_;
goto v_reusejp_2781_;
}
v_reusejp_2781_:
{
lean_object* v___x_2784_; 
if (v_isShared_2734_ == 0)
{
lean_ctor_set(v___x_2733_, 1, v___x_2745_);
lean_ctor_set(v___x_2733_, 0, v___x_2782_);
v___x_2784_ = v___x_2733_;
goto v_reusejp_2783_;
}
else
{
lean_object* v_reuseFailAlloc_2785_; 
v_reuseFailAlloc_2785_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2785_, 0, v___x_2782_);
lean_ctor_set(v_reuseFailAlloc_2785_, 1, v___x_2745_);
v___x_2784_ = v_reuseFailAlloc_2785_;
goto v_reusejp_2783_;
}
v_reusejp_2783_:
{
v_a_2726_ = v___x_2784_;
goto v___jp_2725_;
}
}
}
}
}
}
v___jp_2725_:
{
lean_object* v___x_2727_; lean_object* v___x_2728_; 
v___x_2727_ = lean_nat_add(v_i_2722_, v_step_2724_);
v___x_2728_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg(v_S_2714_, v_T_2718_, v_n_2715_, v_H_2716_, v_y_2717_, v_eta_2719_, v_range_2720_, v_a_2726_, v___x_2727_);
return v___x_2728_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg___boxed(lean_object* v_S_2789_, lean_object* v_n_2790_, lean_object* v_H_2791_, lean_object* v_y_2792_, lean_object* v_T_2793_, lean_object* v_eta_2794_, lean_object* v_range_2795_, lean_object* v_b_2796_, lean_object* v_i_2797_){
_start:
{
double v_eta_boxed_2798_; lean_object* v_res_2799_; 
v_eta_boxed_2798_ = lean_unbox_float(v_eta_2794_);
lean_dec_ref(v_eta_2794_);
v_res_2799_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg(v_S_2789_, v_n_2790_, v_H_2791_, v_y_2792_, v_T_2793_, v_eta_boxed_2798_, v_range_2795_, v_b_2796_, v_i_2797_);
lean_dec(v_i_2797_);
lean_dec_ref(v_range_2795_);
lean_dec(v_T_2793_);
return v_res_2799_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat(lean_object* v_S_2800_, lean_object* v_n_2801_, lean_object* v_T_2802_, double v_eta_2803_, lean_object* v_y_2804_, lean_object* v_H_2805_, lean_object* v_wq_2806_, lean_object* v_wk_2807_, lean_object* v_wv_2808_, lean_object* v_wo_2809_, lean_object* v_v_2810_){
_start:
{
lean_object* v___x_2811_; lean_object* v___f_2812_; lean_object* v___x_2813_; lean_object* v___x_2814_; lean_object* v___x_2815_; lean_object* v___x_2816_; lean_object* v___x_2817_; lean_object* v___x_2818_; lean_object* v___x_2819_; lean_object* v___x_2820_; lean_object* v_W_2821_; lean_object* v___x_2822_; lean_object* v_out_2823_; lean_object* v___x_2824_; lean_object* v___x_2825_; lean_object* v___x_2826_; lean_object* v___x_2827_; lean_object* v___x_2828_; lean_object* v_snd_2829_; 
v___x_2811_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___f_2812_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__1___boxed), 3, 2);
lean_closure_set(v___f_2812_, 0, v___x_2811_);
lean_closure_set(v___f_2812_, 1, v_v_2810_);
v___x_2813_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
lean_inc_n(v_n_2801_, 4);
v___x_2814_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2814_, 0, v_n_2801_);
lean_closure_set(v___x_2814_, 1, v___x_2813_);
lean_closure_set(v___x_2814_, 2, v_wq_2806_);
v___x_2815_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2816_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2816_, 0, v_n_2801_);
lean_closure_set(v___x_2816_, 1, v___x_2815_);
lean_closure_set(v___x_2816_, 2, v_wk_2807_);
v___x_2817_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2818_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2818_, 0, v_n_2801_);
lean_closure_set(v___x_2818_, 1, v___x_2817_);
lean_closure_set(v___x_2818_, 2, v_wv_2808_);
v___x_2819_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1;
v___x_2820_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___lam__0___boxed), 5, 3);
lean_closure_set(v___x_2820_, 0, v_n_2801_);
lean_closure_set(v___x_2820_, 1, v___x_2819_);
lean_closure_set(v___x_2820_, 2, v_wo_2809_);
v_W_2821_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_W_2821_, 0, v___x_2814_);
lean_ctor_set(v_W_2821_, 1, v___x_2816_);
lean_ctor_set(v_W_2821_, 2, v___x_2818_);
lean_ctor_set(v_W_2821_, 3, v___x_2820_);
lean_ctor_set(v_W_2821_, 4, v___f_2812_);
v___x_2822_ = lean_unsigned_to_nat(0u);
v_out_2823_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__0));
v___x_2824_ = lean_unsigned_to_nat(1u);
v___x_2825_ = lean_nat_add(v_T_2802_, v___x_2824_);
v___x_2826_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2826_, 0, v___x_2822_);
lean_ctor_set(v___x_2826_, 1, v___x_2825_);
lean_ctor_set(v___x_2826_, 2, v___x_2824_);
v___x_2827_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2827_, 0, v_W_2821_);
lean_ctor_set(v___x_2827_, 1, v_out_2823_);
v___x_2828_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg(v_S_2800_, v_n_2801_, v_H_2805_, v_y_2804_, v_T_2802_, v_eta_2803_, v___x_2826_, v___x_2827_, v___x_2822_);
lean_dec_ref_known(v___x_2826_, 3);
v_snd_2829_ = lean_ctor_get(v___x_2828_, 1);
lean_inc(v_snd_2829_);
lean_dec_ref(v___x_2828_);
return v_snd_2829_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat___boxed(lean_object* v_S_2830_, lean_object* v_n_2831_, lean_object* v_T_2832_, lean_object* v_eta_2833_, lean_object* v_y_2834_, lean_object* v_H_2835_, lean_object* v_wq_2836_, lean_object* v_wk_2837_, lean_object* v_wv_2838_, lean_object* v_wo_2839_, lean_object* v_v_2840_){
_start:
{
double v_eta_boxed_2841_; lean_object* v_res_2842_; 
v_eta_boxed_2841_ = lean_unbox_float(v_eta_2833_);
lean_dec_ref(v_eta_2833_);
v_res_2842_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat(v_S_2830_, v_n_2831_, v_T_2832_, v_eta_boxed_2841_, v_y_2834_, v_H_2835_, v_wq_2836_, v_wk_2837_, v_wv_2838_, v_wo_2839_, v_v_2840_);
lean_dec(v_T_2832_);
return v_res_2842_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0(lean_object* v_g_2843_, lean_object* v_a_2844_, lean_object* v_as_2845_, lean_object* v_as_x27_2846_, lean_object* v_b_2847_, lean_object* v_a_2848_){
_start:
{
lean_object* v___x_2849_; 
v___x_2849_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___redArg(v_g_2843_, v_a_2844_, v_as_x27_2846_, v_b_2847_);
return v___x_2849_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0___boxed(lean_object* v_g_2850_, lean_object* v_a_2851_, lean_object* v_as_2852_, lean_object* v_as_x27_2853_, lean_object* v_b_2854_, lean_object* v_a_2855_){
_start:
{
lean_object* v_res_2856_; 
v_res_2856_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__0(v_g_2850_, v_a_2851_, v_as_2852_, v_as_x27_2853_, v_b_2854_, v_a_2855_);
lean_dec(v_as_x27_2853_);
lean_dec(v_as_2852_);
return v_res_2856_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1(lean_object* v_g_2857_, lean_object* v___x_2858_, lean_object* v_as_2859_, lean_object* v_as_x27_2860_, lean_object* v_b_2861_, lean_object* v_a_2862_){
_start:
{
lean_object* v___x_2863_; 
v___x_2863_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___redArg(v_g_2857_, v___x_2858_, v_as_x27_2860_, v_b_2861_);
return v___x_2863_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1___boxed(lean_object* v_g_2864_, lean_object* v___x_2865_, lean_object* v_as_2866_, lean_object* v_as_x27_2867_, lean_object* v_b_2868_, lean_object* v_a_2869_){
_start:
{
lean_object* v_res_2870_; 
v_res_2870_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__1(v_g_2864_, v___x_2865_, v_as_2866_, v_as_x27_2867_, v_b_2868_, v_a_2869_);
lean_dec(v_as_x27_2867_);
lean_dec(v_as_2866_);
lean_dec(v___x_2865_);
return v_res_2870_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4(lean_object* v_S_2871_, lean_object* v_n_2872_, lean_object* v_y_2873_, lean_object* v___x_2874_, lean_object* v_H_2875_, lean_object* v_a_2876_, lean_object* v_as_2877_, lean_object* v_as_x27_2878_, lean_object* v_b_2879_, lean_object* v_a_2880_){
_start:
{
lean_object* v___x_2881_; 
v___x_2881_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___redArg(v_S_2871_, v_n_2872_, v_y_2873_, v___x_2874_, v_H_2875_, v_a_2876_, v_as_x27_2878_, v_b_2879_);
return v___x_2881_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4___boxed(lean_object* v_S_2882_, lean_object* v_n_2883_, lean_object* v_y_2884_, lean_object* v___x_2885_, lean_object* v_H_2886_, lean_object* v_a_2887_, lean_object* v_as_2888_, lean_object* v_as_x27_2889_, lean_object* v_b_2890_, lean_object* v_a_2891_){
_start:
{
lean_object* v_res_2892_; 
v_res_2892_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__4(v_S_2882_, v_n_2883_, v_y_2884_, v___x_2885_, v_H_2886_, v_a_2887_, v_as_2888_, v_as_x27_2889_, v_b_2890_, v_a_2891_);
lean_dec(v_as_x27_2889_);
lean_dec(v_as_2888_);
return v_res_2892_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6(lean_object* v_S_2893_, lean_object* v_n_2894_, lean_object* v___x_2895_, lean_object* v_H_2896_, lean_object* v_a_2897_, lean_object* v_as_2898_, lean_object* v_as_x27_2899_, lean_object* v_b_2900_, lean_object* v_a_2901_){
_start:
{
lean_object* v___x_2902_; 
v___x_2902_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___redArg(v_S_2893_, v_n_2894_, v___x_2895_, v_H_2896_, v_a_2897_, v_as_x27_2899_, v_b_2900_);
return v___x_2902_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6___boxed(lean_object* v_S_2903_, lean_object* v_n_2904_, lean_object* v___x_2905_, lean_object* v_H_2906_, lean_object* v_a_2907_, lean_object* v_as_2908_, lean_object* v_as_x27_2909_, lean_object* v_b_2910_, lean_object* v_a_2911_){
_start:
{
lean_object* v_res_2912_; 
v_res_2912_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__6(v_S_2903_, v_n_2904_, v___x_2905_, v_H_2906_, v_a_2907_, v_as_2908_, v_as_x27_2909_, v_b_2910_, v_a_2911_);
lean_dec(v_as_x27_2909_);
lean_dec(v_as_2908_);
return v_res_2912_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8(lean_object* v_S_2913_, lean_object* v_n_2914_, lean_object* v___x_2915_, lean_object* v_H_2916_, lean_object* v_a_2917_, lean_object* v_as_2918_, lean_object* v_as_x27_2919_, lean_object* v_b_2920_, lean_object* v_a_2921_){
_start:
{
lean_object* v___x_2922_; 
v___x_2922_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg(v_S_2913_, v_n_2914_, v___x_2915_, v_H_2916_, v_a_2917_, v_as_x27_2919_, v_b_2920_);
return v___x_2922_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___boxed(lean_object* v_S_2923_, lean_object* v_n_2924_, lean_object* v___x_2925_, lean_object* v_H_2926_, lean_object* v_a_2927_, lean_object* v_as_2928_, lean_object* v_as_x27_2929_, lean_object* v_b_2930_, lean_object* v_a_2931_){
_start:
{
lean_object* v_res_2932_; 
v_res_2932_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8(v_S_2923_, v_n_2924_, v___x_2925_, v_H_2926_, v_a_2927_, v_as_2928_, v_as_x27_2929_, v_b_2930_, v_a_2931_);
lean_dec(v_as_x27_2929_);
lean_dec(v_as_2928_);
lean_dec(v_S_2923_);
return v_res_2932_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9(lean_object* v_S_2933_, lean_object* v_n_2934_, lean_object* v___x_2935_, lean_object* v_H_2936_, lean_object* v_as_2937_, lean_object* v_as_x27_2938_, lean_object* v_b_2939_, lean_object* v_a_2940_){
_start:
{
lean_object* v___x_2941_; 
v___x_2941_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___redArg(v_S_2933_, v_n_2934_, v___x_2935_, v_H_2936_, v_as_x27_2938_, v_b_2939_);
return v___x_2941_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9___boxed(lean_object* v_S_2942_, lean_object* v_n_2943_, lean_object* v___x_2944_, lean_object* v_H_2945_, lean_object* v_as_2946_, lean_object* v_as_x27_2947_, lean_object* v_b_2948_, lean_object* v_a_2949_){
_start:
{
lean_object* v_res_2950_; 
v_res_2950_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__9(v_S_2942_, v_n_2943_, v___x_2944_, v_H_2945_, v_as_2946_, v_as_x27_2947_, v_b_2948_, v_a_2949_);
lean_dec(v_as_x27_2947_);
lean_dec(v_as_2946_);
return v_res_2950_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10(lean_object* v_S_2951_, lean_object* v_n_2952_, lean_object* v___x_2953_, lean_object* v_H_2954_, lean_object* v___x_2955_, lean_object* v_as_2956_, lean_object* v_as_x27_2957_, lean_object* v_b_2958_, lean_object* v_a_2959_){
_start:
{
lean_object* v___x_2960_; 
v___x_2960_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___redArg(v_S_2951_, v_n_2952_, v___x_2953_, v_H_2954_, v___x_2955_, v_as_x27_2957_, v_b_2958_);
return v___x_2960_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10___boxed(lean_object* v_S_2961_, lean_object* v_n_2962_, lean_object* v___x_2963_, lean_object* v_H_2964_, lean_object* v___x_2965_, lean_object* v_as_2966_, lean_object* v_as_x27_2967_, lean_object* v_b_2968_, lean_object* v_a_2969_){
_start:
{
lean_object* v_res_2970_; 
v_res_2970_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__10(v_S_2961_, v_n_2962_, v___x_2963_, v_H_2964_, v___x_2965_, v_as_2966_, v_as_x27_2967_, v_b_2968_, v_a_2969_);
lean_dec(v_as_x27_2967_);
lean_dec(v_as_2966_);
lean_dec(v___x_2965_);
lean_dec(v_S_2961_);
return v_res_2970_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11(lean_object* v_S_2971_, lean_object* v_n_2972_, lean_object* v___x_2973_, lean_object* v_H_2974_, lean_object* v___x_2975_, lean_object* v_as_2976_, lean_object* v_as_x27_2977_, lean_object* v_b_2978_, lean_object* v_a_2979_){
_start:
{
lean_object* v___x_2980_; 
v___x_2980_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___redArg(v_S_2971_, v_n_2972_, v___x_2973_, v_H_2974_, v___x_2975_, v_as_x27_2977_, v_b_2978_);
return v___x_2980_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11___boxed(lean_object* v_S_2981_, lean_object* v_n_2982_, lean_object* v___x_2983_, lean_object* v_H_2984_, lean_object* v___x_2985_, lean_object* v_as_2986_, lean_object* v_as_x27_2987_, lean_object* v_b_2988_, lean_object* v_a_2989_){
_start:
{
lean_object* v_res_2990_; 
v_res_2990_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__11(v_S_2981_, v_n_2982_, v___x_2983_, v_H_2984_, v___x_2985_, v_as_2986_, v_as_x27_2987_, v_b_2988_, v_a_2989_);
lean_dec(v_as_x27_2987_);
lean_dec(v_as_2986_);
lean_dec(v___x_2985_);
return v_res_2990_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12(lean_object* v_S_2991_, lean_object* v_n_2992_, lean_object* v_y_2993_, lean_object* v___x_2994_, lean_object* v_H_2995_, lean_object* v___x_2996_, lean_object* v_as_2997_, lean_object* v_as_x27_2998_, lean_object* v_b_2999_, lean_object* v_a_3000_){
_start:
{
lean_object* v___x_3001_; 
v___x_3001_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___redArg(v_S_2991_, v_n_2992_, v_y_2993_, v___x_2994_, v_H_2995_, v___x_2996_, v_as_x27_2998_, v_b_2999_);
return v___x_3001_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12___boxed(lean_object* v_S_3002_, lean_object* v_n_3003_, lean_object* v_y_3004_, lean_object* v___x_3005_, lean_object* v_H_3006_, lean_object* v___x_3007_, lean_object* v_as_3008_, lean_object* v_as_x27_3009_, lean_object* v_b_3010_, lean_object* v_a_3011_){
_start:
{
lean_object* v_res_3012_; 
v_res_3012_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__12(v_S_3002_, v_n_3003_, v_y_3004_, v___x_3005_, v_H_3006_, v___x_3007_, v_as_3008_, v_as_x27_3009_, v_b_3010_, v_a_3011_);
lean_dec(v_as_x27_3009_);
lean_dec(v_as_3008_);
lean_dec(v___x_3007_);
return v_res_3012_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15(lean_object* v_S_3013_, lean_object* v_n_3014_, lean_object* v_H_3015_, lean_object* v_y_3016_, lean_object* v_T_3017_, double v_eta_3018_, lean_object* v_range_3019_, lean_object* v_b_3020_, lean_object* v_i_3021_, lean_object* v_hs_3022_, lean_object* v_hl_3023_){
_start:
{
lean_object* v___x_3024_; 
v___x_3024_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___redArg(v_S_3013_, v_n_3014_, v_H_3015_, v_y_3016_, v_T_3017_, v_eta_3018_, v_range_3019_, v_b_3020_, v_i_3021_);
return v___x_3024_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15___boxed(lean_object* v_S_3025_, lean_object* v_n_3026_, lean_object* v_H_3027_, lean_object* v_y_3028_, lean_object* v_T_3029_, lean_object* v_eta_3030_, lean_object* v_range_3031_, lean_object* v_b_3032_, lean_object* v_i_3033_, lean_object* v_hs_3034_, lean_object* v_hl_3035_){
_start:
{
double v_eta_boxed_3036_; lean_object* v_res_3037_; 
v_eta_boxed_3036_ = lean_unbox_float(v_eta_3030_);
lean_dec_ref(v_eta_3030_);
v_res_3037_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15(v_S_3025_, v_n_3026_, v_H_3027_, v_y_3028_, v_T_3029_, v_eta_boxed_3036_, v_range_3031_, v_b_3032_, v_i_3033_, v_hs_3034_, v_hl_3035_);
lean_dec(v_i_3033_);
lean_dec_ref(v_range_3031_);
lean_dec(v_T_3029_);
return v_res_3037_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4(lean_object* v_m_3038_, lean_object* v_n_3039_, double v_factor_3040_, lean_object* v_w_3041_, lean_object* v_x_3042_, lean_object* v_i_3043_){
_start:
{
double v___x_3044_; 
v___x_3044_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___redArg(v_n_3039_, v_factor_3040_, v_w_3041_, v_x_3042_, v_i_3043_);
return v___x_3044_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4___boxed(lean_object* v_m_3045_, lean_object* v_n_3046_, lean_object* v_factor_3047_, lean_object* v_w_3048_, lean_object* v_x_3049_, lean_object* v_i_3050_){
_start:
{
double v_factor_boxed_3051_; double v_res_3052_; lean_object* v_r_3053_; 
v_factor_boxed_3051_ = lean_unbox_float(v_factor_3047_);
lean_dec_ref(v_factor_3047_);
v_res_3052_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__4(v_m_3045_, v_n_3046_, v_factor_boxed_3051_, v_w_3048_, v_x_3049_, v_i_3050_);
lean_dec(v_m_3045_);
v_r_3053_ = lean_box_float(v_res_3052_);
return v_r_3053_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7(lean_object* v_S_3054_, lean_object* v_n_3055_, lean_object* v_W_3056_, lean_object* v_H_3057_, lean_object* v_p_3058_, lean_object* v_a_3059_){
_start:
{
double v___x_3060_; 
v___x_3060_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___redArg(v_n_3055_, v_W_3056_, v_H_3057_, v_p_3058_, v_a_3059_);
return v___x_3060_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7___boxed(lean_object* v_S_3061_, lean_object* v_n_3062_, lean_object* v_W_3063_, lean_object* v_H_3064_, lean_object* v_p_3065_, lean_object* v_a_3066_){
_start:
{
double v_res_3067_; lean_object* v_r_3068_; 
v_res_3067_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gV___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__7(v_S_3061_, v_n_3062_, v_W_3063_, v_H_3064_, v_p_3065_, v_a_3066_);
lean_dec(v_S_3061_);
v_r_3068_ = lean_box_float(v_res_3067_);
return v_r_3068_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8(lean_object* v_Tq_3069_, lean_object* v_Tk_3070_, lean_object* v_d_3071_, lean_object* v_g_3072_, lean_object* v_v_3073_, lean_object* v_q_3074_, lean_object* v_k_3075_){
_start:
{
double v___x_3076_; 
v___x_3076_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___redArg(v_d_3071_, v_g_3072_, v_v_3073_, v_q_3074_, v_k_3075_);
return v___x_3076_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8___boxed(lean_object* v_Tq_3077_, lean_object* v_Tk_3078_, lean_object* v_d_3079_, lean_object* v_g_3080_, lean_object* v_v_3081_, lean_object* v_q_3082_, lean_object* v_k_3083_){
_start:
{
double v_res_3084_; lean_object* v_r_3085_; 
v_res_3084_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__8(v_Tq_3077_, v_Tk_3078_, v_d_3079_, v_g_3080_, v_v_3081_, v_q_3082_, v_k_3083_);
lean_dec(v_Tk_3078_);
lean_dec(v_Tq_3077_);
v_r_3085_ = lean_box_float(v_res_3084_);
return v_r_3085_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14(lean_object* v_S_3086_, lean_object* v_n_3087_, lean_object* v_W_3088_, lean_object* v_H_3089_, lean_object* v_p_3090_, lean_object* v_a_3091_){
_start:
{
double v___x_3092_; 
v___x_3092_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___redArg(v_n_3087_, v_W_3088_, v_H_3089_, v_p_3090_, v_a_3091_);
return v___x_3092_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14___boxed(lean_object* v_S_3093_, lean_object* v_n_3094_, lean_object* v_W_3095_, lean_object* v_H_3096_, lean_object* v_p_3097_, lean_object* v_a_3098_){
_start:
{
double v_res_3099_; lean_object* v_r_3100_; 
v_res_3099_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gQ___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__14(v_S_3093_, v_n_3094_, v_W_3095_, v_H_3096_, v_p_3097_, v_a_3098_);
lean_dec(v_S_3093_);
v_r_3100_ = lean_box_float(v_res_3099_);
return v_r_3100_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15(lean_object* v_S_3101_, lean_object* v_n_3102_, lean_object* v_W_3103_, lean_object* v_H_3104_, lean_object* v_p_3105_, lean_object* v_a_3106_){
_start:
{
double v___x_3107_; 
v___x_3107_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___redArg(v_n_3102_, v_W_3103_, v_H_3104_, v_p_3105_, v_a_3106_);
return v___x_3107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15___boxed(lean_object* v_S_3108_, lean_object* v_n_3109_, lean_object* v_W_3110_, lean_object* v_H_3111_, lean_object* v_p_3112_, lean_object* v_a_3113_){
_start:
{
double v_res_3114_; lean_object* v_r_3115_; 
v_res_3114_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_gK___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__15(v_S_3108_, v_n_3109_, v_W_3110_, v_H_3111_, v_p_3112_, v_a_3113_);
lean_dec(v_S_3108_);
v_r_3115_ = lean_box_float(v_res_3114_);
return v_r_3115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30(lean_object* v_S_3116_, lean_object* v_T_3117_, lean_object* v_n_3118_, lean_object* v_H_3119_, lean_object* v_y_3120_, double v_eta_3121_, lean_object* v_range_3122_, lean_object* v_b_3123_, lean_object* v_i_3124_, lean_object* v_hs_3125_, lean_object* v_hl_3126_){
_start:
{
lean_object* v___x_3127_; 
v___x_3127_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg(v_S_3116_, v_T_3117_, v_n_3118_, v_H_3119_, v_y_3120_, v_eta_3121_, v_range_3122_, v_b_3123_, v_i_3124_);
return v___x_3127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___boxed(lean_object* v_S_3128_, lean_object* v_T_3129_, lean_object* v_n_3130_, lean_object* v_H_3131_, lean_object* v_y_3132_, lean_object* v_eta_3133_, lean_object* v_range_3134_, lean_object* v_b_3135_, lean_object* v_i_3136_, lean_object* v_hs_3137_, lean_object* v_hl_3138_){
_start:
{
double v_eta_boxed_3139_; lean_object* v_res_3140_; 
v_eta_boxed_3139_ = lean_unbox_float(v_eta_3133_);
lean_dec_ref(v_eta_3133_);
v_res_3140_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30(v_S_3128_, v_T_3129_, v_n_3130_, v_H_3131_, v_y_3132_, v_eta_boxed_3139_, v_range_3134_, v_b_3135_, v_i_3136_, v_hs_3137_, v_hl_3138_);
lean_dec_ref(v_range_3134_);
lean_dec(v_T_3129_);
return v_res_3140_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16(lean_object* v_Tq_3141_, lean_object* v_Tk_3142_, lean_object* v_d_3143_, double v_factor_3144_, lean_object* v_a_3145_, lean_object* v_b_3146_, lean_object* v_q_3147_, lean_object* v_k_3148_){
_start:
{
double v___x_3149_; 
v___x_3149_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___redArg(v_d_3143_, v_factor_3144_, v_a_3145_, v_b_3146_, v_q_3147_, v_k_3148_);
return v___x_3149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16___boxed(lean_object* v_Tq_3150_, lean_object* v_Tk_3151_, lean_object* v_d_3152_, lean_object* v_factor_3153_, lean_object* v_a_3154_, lean_object* v_b_3155_, lean_object* v_q_3156_, lean_object* v_k_3157_){
_start:
{
double v_factor_boxed_3158_; double v_res_3159_; lean_object* v_r_3160_; 
v_factor_boxed_3158_ = lean_unbox_float(v_factor_3153_);
lean_dec_ref(v_factor_3153_);
v_res_3159_ = lp_TensorEngine_TensorEngine_Ops_contract___at___00TensorEngine_Programs_AttnNet_Gen_gSc___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__7_spec__16(v_Tq_3150_, v_Tk_3151_, v_d_3152_, v_factor_boxed_3158_, v_a_3154_, v_b_3155_, v_q_3156_, v_k_3157_);
lean_dec(v_Tk_3151_);
lean_dec(v_Tq_3150_);
v_r_3160_ = lean_box_float(v_res_3159_);
return v_r_3160_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19(lean_object* v_Tq_3161_, lean_object* v_Tk_3162_, lean_object* v_d_3163_, lean_object* v_p_3164_, lean_object* v_v_3165_, lean_object* v_q_3166_, lean_object* v_c_3167_){
_start:
{
double v___x_3168_; 
v___x_3168_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___redArg(v_Tk_3162_, v_p_3164_, v_v_3165_, v_q_3166_, v_c_3167_);
return v___x_3168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19___boxed(lean_object* v_Tq_3169_, lean_object* v_Tk_3170_, lean_object* v_d_3171_, lean_object* v_p_3172_, lean_object* v_v_3173_, lean_object* v_q_3174_, lean_object* v_c_3175_){
_start:
{
double v_res_3176_; lean_object* v_r_3177_; 
v_res_3176_ = lp_TensorEngine_TensorEngine_Ops_attendMap___at___00TensorEngine_Programs_AttnNet_Gen_gA___at___00TensorEngine_Programs_AttnNet_Gen_gY___at___00TensorEngine_Programs_AttnNet_Gen_gF___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__2_spec__3_spec__5_spec__19(v_Tq_3169_, v_Tk_3170_, v_d_3171_, v_p_3172_, v_v_3173_, v_q_3174_, v_c_3175_);
lean_dec(v_d_3171_);
lean_dec(v_Tq_3169_);
v_r_3177_ = lean_box_float(v_res_3176_);
return v_r_3177_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11(lean_object* v_m_3178_, lean_object* v_n_3179_, double v_factor_3180_, lean_object* v_w_3181_, lean_object* v_x_3182_, lean_object* v_j_3183_){
_start:
{
double v___x_3184_; 
v___x_3184_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___redArg(v_m_3178_, v_factor_3180_, v_w_3181_, v_x_3182_, v_j_3183_);
return v___x_3184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11___boxed(lean_object* v_m_3185_, lean_object* v_n_3186_, lean_object* v_factor_3187_, lean_object* v_w_3188_, lean_object* v_x_3189_, lean_object* v_j_3190_){
_start:
{
double v_factor_boxed_3191_; double v_res_3192_; lean_object* v_r_3193_; 
v_factor_boxed_3191_ = lean_unbox_float(v_factor_3187_);
lean_dec_ref(v_factor_3187_);
v_res_3192_ = lp_TensorEngine_TensorEngine_Ops_linearT___at___00TensorEngine_Programs_AttnNet_Gen_gbA___at___00TensorEngine_Programs_AttnNet_Gen_gbPm___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__3_spec__6_spec__11(v_m_3185_, v_n_3186_, v_factor_boxed_3191_, v_w_3188_, v_x_3189_, v_j_3190_);
lean_dec(v_n_3186_);
v_r_3193_ = lean_box_float(v_res_3192_);
return v_r_3193_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39(lean_object* v_Tq_3194_, lean_object* v_Tk_3195_, lean_object* v_d_3196_, double v_factor_3197_, lean_object* v_dS_3198_, lean_object* v_b_3199_, lean_object* v_q_3200_, lean_object* v_c_3201_){
_start:
{
double v___x_3202_; 
v___x_3202_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___redArg(v_Tk_3195_, v_factor_3197_, v_dS_3198_, v_b_3199_, v_q_3200_, v_c_3201_);
return v___x_3202_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39___boxed(lean_object* v_Tq_3203_, lean_object* v_Tk_3204_, lean_object* v_d_3205_, lean_object* v_factor_3206_, lean_object* v_dS_3207_, lean_object* v_b_3208_, lean_object* v_q_3209_, lean_object* v_c_3210_){
_start:
{
double v_factor_boxed_3211_; double v_res_3212_; lean_object* v_r_3213_; 
v_factor_boxed_3211_ = lean_unbox_float(v_factor_3206_);
lean_dec_ref(v_factor_3206_);
v_res_3212_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___at___00TensorEngine_Programs_AttnNet_Gen_gbQ___at___00TensorEngine_Programs_AttnNet_Gen_ggWQ___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__23_spec__31_spec__39(v_Tq_3203_, v_Tk_3204_, v_d_3205_, v_factor_boxed_3211_, v_dS_3207_, v_b_3208_, v_q_3209_, v_c_3210_);
lean_dec(v_d_3205_);
lean_dec(v_Tq_3203_);
v_r_3213_ = lean_box_float(v_res_3212_);
return v_r_3213_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42(lean_object* v_Tq_3214_, lean_object* v_Tk_3215_, lean_object* v_d_3216_, double v_factor_3217_, lean_object* v_dS_3218_, lean_object* v_a_3219_, lean_object* v_k_3220_, lean_object* v_c_3221_){
_start:
{
double v___x_3222_; 
v___x_3222_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___redArg(v_Tq_3214_, v_factor_3217_, v_dS_3218_, v_a_3219_, v_k_3220_, v_c_3221_);
return v___x_3222_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42___boxed(lean_object* v_Tq_3223_, lean_object* v_Tk_3224_, lean_object* v_d_3225_, lean_object* v_factor_3226_, lean_object* v_dS_3227_, lean_object* v_a_3228_, lean_object* v_k_3229_, lean_object* v_c_3230_){
_start:
{
double v_factor_boxed_3231_; double v_res_3232_; lean_object* v_r_3233_; 
v_factor_boxed_3231_ = lean_unbox_float(v_factor_3226_);
lean_dec_ref(v_factor_3226_);
v_res_3232_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___at___00TensorEngine_Programs_AttnNet_Gen_gbK___at___00TensorEngine_Programs_AttnNet_Gen_ggWK___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__24_spec__33_spec__42(v_Tq_3223_, v_Tk_3224_, v_d_3225_, v_factor_boxed_3231_, v_dS_3227_, v_a_3228_, v_k_3229_, v_c_3230_);
lean_dec(v_d_3225_);
lean_dec(v_Tk_3224_);
v_r_3233_ = lean_box_float(v_res_3232_);
return v_r_3233_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45(lean_object* v_Tq_3234_, lean_object* v_Tk_3235_, lean_object* v_d_3236_, lean_object* v_p_3237_, lean_object* v_g_3238_, lean_object* v_k_3239_, lean_object* v_c_3240_){
_start:
{
double v___x_3241_; 
v___x_3241_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___redArg(v_Tq_3234_, v_p_3237_, v_g_3238_, v_k_3239_, v_c_3240_);
return v___x_3241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45___boxed(lean_object* v_Tq_3242_, lean_object* v_Tk_3243_, lean_object* v_d_3244_, lean_object* v_p_3245_, lean_object* v_g_3246_, lean_object* v_k_3247_, lean_object* v_c_3248_){
_start:
{
double v_res_3249_; lean_object* v_r_3250_; 
v_res_3249_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___at___00TensorEngine_Programs_AttnNet_Gen_gbV___at___00TensorEngine_Programs_AttnNet_Gen_ggWV___at___00TensorEngine_Programs_AttnNet_Gen_gStep___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__13_spec__25_spec__35_spec__45(v_Tq_3242_, v_Tk_3243_, v_d_3244_, v_p_3245_, v_g_3246_, v_k_3247_, v_c_3248_);
lean_dec(v_d_3244_);
lean_dec(v_Tk_3243_);
v_r_3250_ = lean_box_float(v_res_3249_);
return v_r_3250_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47(lean_object* v_T_3251_, lean_object* v_q_3252_, lean_object* v_s_3253_, double v_x_3254_, lean_object* v_x_3255_){
_start:
{
double v___x_3256_; 
v___x_3256_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___redArg(v_q_3252_, v_s_3253_, v_x_3254_, v_x_3255_);
return v___x_3256_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47___boxed(lean_object* v_T_3257_, lean_object* v_q_3258_, lean_object* v_s_3259_, lean_object* v_x_3260_, lean_object* v_x_3261_){
_start:
{
double v_x_7032__boxed_3262_; double v_res_3263_; lean_object* v_r_3264_; 
v_x_7032__boxed_3262_ = lean_unbox_float(v_x_3260_);
lean_dec_ref(v_x_3260_);
v_res_3263_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_rowMax___at___00TensorEngine_Ops_causalExp___at___00TensorEngine_Ops_causalSoftmaxRow___at___00TensorEngine_Ops_causalSoftmax___at___00TensorEngine_Programs_AttnNet_Gen_gP___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__5_spec__11_spec__18_spec__31_spec__42_spec__47(v_T_3257_, v_q_3258_, v_s_3259_, v_x_7032__boxed_3262_, v_x_3261_);
lean_dec(v_q_3258_);
lean_dec(v_T_3257_);
v_r_3264_ = lean_box_float(v_res_3263_);
return v_r_3264_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1(lean_object* v_off_3266_, lean_object* v___x_3267_, size_t v_sz_3268_, size_t v_i_3269_, lean_object* v_bs_3270_){
_start:
{
uint8_t v___x_3271_; 
v___x_3271_ = lean_usize_dec_lt(v_i_3269_, v_sz_3268_);
if (v___x_3271_ == 0)
{
return v_bs_3270_;
}
else
{
lean_object* v___x_3272_; lean_object* v_v_3273_; lean_object* v___x_3274_; lean_object* v_bs_x27_3275_; lean_object* v___x_3276_; lean_object* v___x_3277_; double v___x_3278_; size_t v___x_3279_; size_t v___x_3280_; lean_object* v___x_3281_; lean_object* v___x_3282_; 
v___x_3272_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0));
v_v_3273_ = lean_array_uget(v_bs_3270_, v_i_3269_);
v___x_3274_ = lean_unsigned_to_nat(0u);
v_bs_x27_3275_ = lean_array_uset(v_bs_3270_, v_i_3269_, v___x_3274_);
v___x_3276_ = lean_nat_add(v_off_3266_, v_v_3273_);
lean_dec(v_v_3273_);
v___x_3277_ = lean_array_get_borrowed(v___x_3272_, v___x_3267_, v___x_3276_);
lean_dec(v___x_3276_);
lean_inc(v___x_3277_);
v___x_3278_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF(v___x_3277_);
v___x_3279_ = ((size_t)1ULL);
v___x_3280_ = lean_usize_add(v_i_3269_, v___x_3279_);
v___x_3281_ = lean_box_float(v___x_3278_);
v___x_3282_ = lean_array_uset(v_bs_x27_3275_, v_i_3269_, v___x_3281_);
v_i_3269_ = v___x_3280_;
v_bs_3270_ = v___x_3282_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___boxed(lean_object* v_off_3284_, lean_object* v___x_3285_, lean_object* v_sz_3286_, lean_object* v_i_3287_, lean_object* v_bs_3288_){
_start:
{
size_t v_sz_boxed_3289_; size_t v_i_boxed_3290_; lean_object* v_res_3291_; 
v_sz_boxed_3289_ = lean_unbox_usize(v_sz_3286_);
lean_dec(v_sz_3286_);
v_i_boxed_3290_ = lean_unbox_usize(v_i_3287_);
lean_dec(v_i_3287_);
v_res_3291_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1(v_off_3284_, v___x_3285_, v_sz_boxed_3289_, v_i_boxed_3290_, v_bs_3288_);
lean_dec_ref(v___x_3285_);
lean_dec(v_off_3284_);
return v_res_3291_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___lam__0(lean_object* v___x_3292_, lean_object* v_off_3293_, lean_object* v_len_3294_){
_start:
{
lean_object* v___x_3295_; size_t v_sz_3296_; size_t v___x_3297_; lean_object* v___x_3298_; 
v___x_3295_ = l_Array_range(v_len_3294_);
v_sz_3296_ = lean_array_size(v___x_3295_);
v___x_3297_ = ((size_t)0ULL);
v___x_3298_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1(v_off_3293_, v___x_3292_, v_sz_3296_, v___x_3297_, v___x_3295_);
return v___x_3298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___lam__0___boxed(lean_object* v___x_3299_, lean_object* v_off_3300_, lean_object* v_len_3301_){
_start:
{
lean_object* v_res_3302_; 
v_res_3302_ = lp_TensorEngine_main___lam__0(v___x_3299_, v_off_3300_, v_len_3301_);
lean_dec(v_off_3300_);
lean_dec_ref(v___x_3299_);
return v_res_3302_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2(lean_object* v_s_3303_){
_start:
{
lean_object* v___x_3305_; lean_object* v_putStr_3306_; lean_object* v___x_3307_; 
v___x_3305_ = lean_get_stdout();
v_putStr_3306_ = lean_ctor_get(v___x_3305_, 4);
lean_inc_ref(v_putStr_3306_);
lean_dec_ref(v___x_3305_);
v___x_3307_ = lean_apply_2(v_putStr_3306_, v_s_3303_, lean_box(0));
return v___x_3307_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2___boxed(lean_object* v_s_3308_, lean_object* v_a_3309_){
_start:
{
lean_object* v_res_3310_; 
v_res_3310_ = lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2(v_s_3308_);
return v_res_3310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_IO_println___at___00main_spec__2(lean_object* v_s_3311_){
_start:
{
uint32_t v___x_3313_; lean_object* v___x_3314_; lean_object* v___x_3315_; 
v___x_3313_ = 10;
v___x_3314_ = lean_string_push(v_s_3311_, v___x_3313_);
v___x_3315_ = lp_TensorEngine_IO_print___at___00IO_println___at___00main_spec__2_spec__2(v___x_3314_);
return v___x_3315_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_IO_println___at___00main_spec__2___boxed(lean_object* v_s_3316_, lean_object* v_a_3317_){
_start:
{
lean_object* v_res_3318_; 
v_res_3318_ = lp_TensorEngine_IO_println___at___00main_spec__2(v_s_3316_);
return v_res_3318_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3(lean_object* v_as_3319_, size_t v_sz_3320_, size_t v_i_3321_, lean_object* v_b_3322_){
_start:
{
uint8_t v___x_3324_; 
v___x_3324_ = lean_usize_dec_lt(v_i_3321_, v_sz_3320_);
if (v___x_3324_ == 0)
{
lean_object* v___x_3325_; 
v___x_3325_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_3325_, 0, v_b_3322_);
return v___x_3325_;
}
else
{
lean_object* v_a_3326_; lean_object* v___x_3327_; 
v_a_3326_ = lean_array_uget_borrowed(v_as_3319_, v_i_3321_);
lean_inc(v_a_3326_);
v___x_3327_ = lp_TensorEngine_IO_println___at___00main_spec__2(v_a_3326_);
if (lean_obj_tag(v___x_3327_) == 0)
{
lean_object* v___x_3328_; size_t v___x_3329_; size_t v___x_3330_; 
lean_dec_ref_known(v___x_3327_, 1);
v___x_3328_ = lean_box(0);
v___x_3329_ = ((size_t)1ULL);
v___x_3330_ = lean_usize_add(v_i_3321_, v___x_3329_);
v_i_3321_ = v___x_3330_;
v_b_3322_ = v___x_3328_;
goto _start;
}
else
{
return v___x_3327_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3___boxed(lean_object* v_as_3332_, lean_object* v_sz_3333_, lean_object* v_i_3334_, lean_object* v_b_3335_, lean_object* v___y_3336_){
_start:
{
size_t v_sz_boxed_3337_; size_t v_i_boxed_3338_; lean_object* v_res_3339_; 
v_sz_boxed_3337_ = lean_unbox_usize(v_sz_3333_);
lean_dec(v_sz_3333_);
v_i_boxed_3338_ = lean_unbox_usize(v_i_3334_);
lean_dec(v_i_3334_);
v_res_3339_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3(v_as_3332_, v_sz_boxed_3337_, v_i_boxed_3338_, v_b_3335_);
lean_dec_ref(v_as_3332_);
return v_res_3339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00main_spec__0(lean_object* v_a_3340_, lean_object* v_a_3341_){
_start:
{
if (lean_obj_tag(v_a_3340_) == 0)
{
lean_object* v___x_3342_; 
v___x_3342_ = l_List_reverse___redArg(v_a_3341_);
return v___x_3342_;
}
else
{
lean_object* v_head_3343_; lean_object* v_tail_3344_; lean_object* v___x_3346_; uint8_t v_isShared_3347_; uint8_t v_isSharedCheck_3355_; 
v_head_3343_ = lean_ctor_get(v_a_3340_, 0);
v_tail_3344_ = lean_ctor_get(v_a_3340_, 1);
v_isSharedCheck_3355_ = !lean_is_exclusive(v_a_3340_);
if (v_isSharedCheck_3355_ == 0)
{
v___x_3346_ = v_a_3340_;
v_isShared_3347_ = v_isSharedCheck_3355_;
goto v_resetjp_3345_;
}
else
{
lean_inc(v_tail_3344_);
lean_inc(v_head_3343_);
lean_dec(v_a_3340_);
v___x_3346_ = lean_box(0);
v_isShared_3347_ = v_isSharedCheck_3355_;
goto v_resetjp_3345_;
}
v_resetjp_3345_:
{
lean_object* v___x_3348_; uint8_t v___x_3349_; 
v___x_3348_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0));
v___x_3349_ = lean_string_dec_eq(v_head_3343_, v___x_3348_);
if (v___x_3349_ == 0)
{
lean_object* v___x_3351_; 
if (v_isShared_3347_ == 0)
{
lean_ctor_set(v___x_3346_, 1, v_a_3341_);
v___x_3351_ = v___x_3346_;
goto v_reusejp_3350_;
}
else
{
lean_object* v_reuseFailAlloc_3353_; 
v_reuseFailAlloc_3353_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_3353_, 0, v_head_3343_);
lean_ctor_set(v_reuseFailAlloc_3353_, 1, v_a_3341_);
v___x_3351_ = v_reuseFailAlloc_3353_;
goto v_reusejp_3350_;
}
v_reusejp_3350_:
{
v_a_3340_ = v_tail_3344_;
v_a_3341_ = v___x_3351_;
goto _start;
}
}
else
{
lean_del_object(v___x_3346_);
lean_dec(v_head_3343_);
v_a_3340_ = v_tail_3344_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_3357_; lean_object* v_getLine_3358_; lean_object* v___x_3359_; 
v___x_3357_ = lean_get_stdin();
v_getLine_3358_ = lean_ctor_get(v___x_3357_, 3);
lean_inc_ref(v_getLine_3358_);
lean_dec_ref(v___x_3357_);
v___x_3359_ = lean_apply_1(v_getLine_3358_, lean_box(0));
if (lean_obj_tag(v___x_3359_) == 0)
{
lean_object* v_a_3360_; lean_object* v___x_3361_; lean_object* v___x_3362_; lean_object* v___x_3363_; lean_object* v___x_3364_; lean_object* v___x_3365_; lean_object* v___x_3366_; lean_object* v___x_3367_; lean_object* v___x_3368_; lean_object* v___x_3369_; lean_object* v___x_3370_; lean_object* v___x_3371_; lean_object* v___x_3372_; lean_object* v___x_3373_; lean_object* v___x_3374_; lean_object* v___x_3375_; lean_object* v___x_3376_; lean_object* v___x_3377_; lean_object* v___x_3378_; lean_object* v___x_3379_; lean_object* v___x_3380_; lean_object* v___x_3381_; lean_object* v___x_3382_; lean_object* v___x_3383_; lean_object* v___x_3384_; lean_object* v___x_3385_; lean_object* v___x_3386_; lean_object* v___x_3387_; double v___x_3388_; lean_object* v___x_3389_; lean_object* v___x_3390_; lean_object* v___x_3391_; lean_object* v___x_3392_; lean_object* v___x_3393_; lean_object* v___x_3394_; lean_object* v___x_3395_; lean_object* v___x_3396_; lean_object* v___x_3397_; lean_object* v___x_3398_; lean_object* v___x_3399_; lean_object* v___x_3400_; lean_object* v___x_3401_; lean_object* v___x_3402_; lean_object* v___x_3403_; lean_object* v___x_3404_; lean_object* v___x_3405_; lean_object* v___x_3406_; lean_object* v___x_3407_; lean_object* v___x_3408_; lean_object* v___x_3409_; lean_object* v___x_3410_; lean_object* v___x_3411_; lean_object* v___x_3412_; size_t v_sz_3413_; size_t v___x_3414_; lean_object* v___x_3415_; 
v_a_3360_ = lean_ctor_get(v___x_3359_, 0);
lean_inc(v_a_3360_);
lean_dec_ref_known(v___x_3359_, 1);
v___x_3361_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_mapMUnsafe_map___at___00main_spec__1___closed__0));
v___x_3362_ = lean_unsigned_to_nat(0u);
v___x_3363_ = lean_string_utf8_byte_size(v_a_3360_);
v___x_3364_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_3364_, 0, v_a_3360_);
lean_ctor_set(v___x_3364_, 1, v___x_3362_);
lean_ctor_set(v___x_3364_, 2, v___x_3363_);
v___x_3365_ = l_String_Slice_trimAscii(v___x_3364_);
v___x_3366_ = l_String_Slice_toString(v___x_3365_);
lean_dec_ref(v___x_3365_);
v___x_3367_ = ((lean_object*)(lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00__private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__15_spec__30___redArg___closed__1));
v___x_3368_ = lean_box(0);
v___x_3369_ = l_String_splitOnAux(v___x_3366_, v___x_3367_, v___x_3362_, v___x_3362_, v___x_3362_, v___x_3368_);
lean_dec_ref(v___x_3366_);
v___x_3370_ = lp_TensorEngine_List_filterTR_loop___at___00main_spec__0(v___x_3369_, v___x_3368_);
v___x_3371_ = lean_array_mk(v___x_3370_);
v___x_3372_ = lean_array_get_borrowed(v___x_3361_, v___x_3371_, v___x_3362_);
v___x_3373_ = lean_string_utf8_byte_size(v___x_3372_);
lean_inc(v___x_3372_);
v___x_3374_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_3374_, 0, v___x_3372_);
lean_ctor_set(v___x_3374_, 1, v___x_3362_);
lean_ctor_set(v___x_3374_, 2, v___x_3373_);
v___x_3375_ = l_String_Slice_toNat_x21(v___x_3374_);
lean_dec_ref_known(v___x_3374_, 3);
v___x_3376_ = lean_unsigned_to_nat(1u);
v___x_3377_ = lean_array_get_borrowed(v___x_3361_, v___x_3371_, v___x_3376_);
v___x_3378_ = lean_string_utf8_byte_size(v___x_3377_);
lean_inc(v___x_3377_);
v___x_3379_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_3379_, 0, v___x_3377_);
lean_ctor_set(v___x_3379_, 1, v___x_3362_);
lean_ctor_set(v___x_3379_, 2, v___x_3378_);
v___x_3380_ = l_String_Slice_toNat_x21(v___x_3379_);
lean_dec_ref_known(v___x_3379_, 3);
v___x_3381_ = lean_unsigned_to_nat(2u);
v___x_3382_ = lean_array_get_borrowed(v___x_3361_, v___x_3371_, v___x_3381_);
v___x_3383_ = lean_string_utf8_byte_size(v___x_3382_);
lean_inc(v___x_3382_);
v___x_3384_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_3384_, 0, v___x_3382_);
lean_ctor_set(v___x_3384_, 1, v___x_3362_);
lean_ctor_set(v___x_3384_, 2, v___x_3383_);
v___x_3385_ = l_String_Slice_toNat_x21(v___x_3384_);
lean_dec_ref_known(v___x_3384_, 3);
v___x_3386_ = lean_unsigned_to_nat(3u);
v___x_3387_ = lean_array_get(v___x_3361_, v___x_3371_, v___x_3386_);
v___x_3388_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_NetFloat_0__TensorEngine_Programs_AttnNet_Gen_toF(v___x_3387_);
v___x_3389_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_3375_);
v___x_3390_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3389_, v___x_3375_);
v___x_3391_ = lean_nat_add(v___x_3389_, v___x_3375_);
v___x_3392_ = lean_nat_mul(v___x_3375_, v___x_3380_);
lean_inc(v___x_3392_);
v___x_3393_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3391_, v___x_3392_);
v___x_3394_ = lean_nat_add(v___x_3391_, v___x_3392_);
lean_dec(v___x_3392_);
lean_dec(v___x_3391_);
v___x_3395_ = lean_nat_mul(v___x_3380_, v___x_3380_);
lean_inc_n(v___x_3395_, 3);
v___x_3396_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3394_, v___x_3395_);
v___x_3397_ = lean_nat_add(v___x_3394_, v___x_3395_);
v___x_3398_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3397_, v___x_3395_);
lean_dec(v___x_3397_);
v___x_3399_ = lean_nat_mul(v___x_3381_, v___x_3380_);
v___x_3400_ = lean_nat_mul(v___x_3399_, v___x_3380_);
lean_dec(v___x_3399_);
v___x_3401_ = lean_nat_add(v___x_3394_, v___x_3400_);
lean_dec(v___x_3400_);
v___x_3402_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3401_, v___x_3395_);
lean_dec(v___x_3401_);
v___x_3403_ = lean_nat_mul(v___x_3386_, v___x_3380_);
v___x_3404_ = lean_nat_mul(v___x_3403_, v___x_3380_);
lean_dec(v___x_3403_);
v___x_3405_ = lean_nat_add(v___x_3394_, v___x_3404_);
lean_dec(v___x_3404_);
v___x_3406_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3405_, v___x_3395_);
lean_dec(v___x_3405_);
v___x_3407_ = lean_nat_mul(v___x_3389_, v___x_3380_);
v___x_3408_ = lean_nat_mul(v___x_3407_, v___x_3380_);
lean_dec(v___x_3407_);
v___x_3409_ = lean_nat_add(v___x_3394_, v___x_3408_);
lean_dec(v___x_3408_);
lean_dec(v___x_3394_);
lean_inc(v___x_3380_);
v___x_3410_ = lp_TensorEngine_main___lam__0(v___x_3371_, v___x_3409_, v___x_3380_);
lean_dec(v___x_3409_);
lean_dec_ref(v___x_3371_);
v___x_3411_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Gen_runFloat(v___x_3375_, v___x_3380_, v___x_3385_, v___x_3388_, v___x_3390_, v___x_3393_, v___x_3396_, v___x_3398_, v___x_3402_, v___x_3406_, v___x_3410_);
lean_dec(v___x_3385_);
v___x_3412_ = lean_box(0);
v_sz_3413_ = lean_array_size(v___x_3411_);
v___x_3414_ = ((size_t)0ULL);
v___x_3415_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_forIn_x27Unsafe_loop___at___00main_spec__3(v___x_3411_, v_sz_3413_, v___x_3414_, v___x_3412_);
lean_dec_ref(v___x_3411_);
if (lean_obj_tag(v___x_3415_) == 0)
{
lean_object* v___x_3417_; uint8_t v_isShared_3418_; uint8_t v_isSharedCheck_3422_; 
v_isSharedCheck_3422_ = !lean_is_exclusive(v___x_3415_);
if (v_isSharedCheck_3422_ == 0)
{
lean_object* v_unused_3423_; 
v_unused_3423_ = lean_ctor_get(v___x_3415_, 0);
lean_dec(v_unused_3423_);
v___x_3417_ = v___x_3415_;
v_isShared_3418_ = v_isSharedCheck_3422_;
goto v_resetjp_3416_;
}
else
{
lean_dec(v___x_3415_);
v___x_3417_ = lean_box(0);
v_isShared_3418_ = v_isSharedCheck_3422_;
goto v_resetjp_3416_;
}
v_resetjp_3416_:
{
lean_object* v___x_3420_; 
if (v_isShared_3418_ == 0)
{
lean_ctor_set(v___x_3417_, 0, v___x_3412_);
v___x_3420_ = v___x_3417_;
goto v_reusejp_3419_;
}
else
{
lean_object* v_reuseFailAlloc_3421_; 
v_reuseFailAlloc_3421_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_3421_, 0, v___x_3412_);
v___x_3420_ = v_reuseFailAlloc_3421_;
goto v_reusejp_3419_;
}
v_reusejp_3419_:
{
return v___x_3420_;
}
}
}
else
{
return v___x_3415_;
}
}
else
{
lean_object* v_a_3424_; lean_object* v___x_3426_; uint8_t v_isShared_3427_; uint8_t v_isSharedCheck_3431_; 
v_a_3424_ = lean_ctor_get(v___x_3359_, 0);
v_isSharedCheck_3431_ = !lean_is_exclusive(v___x_3359_);
if (v_isSharedCheck_3431_ == 0)
{
v___x_3426_ = v___x_3359_;
v_isShared_3427_ = v_isSharedCheck_3431_;
goto v_resetjp_3425_;
}
else
{
lean_inc(v_a_3424_);
lean_dec(v___x_3359_);
v___x_3426_ = lean_box(0);
v_isShared_3427_ = v_isSharedCheck_3431_;
goto v_resetjp_3425_;
}
v_resetjp_3425_:
{
lean_object* v___x_3429_; 
if (v_isShared_3427_ == 0)
{
v___x_3429_ = v___x_3426_;
goto v_reusejp_3428_;
}
else
{
lean_object* v_reuseFailAlloc_3430_; 
v_reuseFailAlloc_3430_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_3430_, 0, v_a_3424_);
v___x_3429_ = v_reuseFailAlloc_3430_;
goto v_reusejp_3428_;
}
v_reusejp_3428_:
{
return v___x_3429_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_3432_){
_start:
{
lean_object* v_res_3433_; 
v_res_3433_ = _lean_main();
return v_res_3433_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Attention(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_NetFloat(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1 = _init_lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Programs_AttnNet_Gen_runFloat_spec__8___redArg___boxed__const__1);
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
  res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_NetFloat(1 /* builtin */);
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
