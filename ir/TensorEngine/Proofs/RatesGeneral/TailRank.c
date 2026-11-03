// Lean compiler output
// Module: TensorEngine.Proofs.RatesGeneral.TailRank
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.General.X.MDefs public import TensorEngine.Proofs.RatesGeneral.TailChol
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
lean_object* l_List_range(lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0(lean_object* v_cl_1_, lean_object* v_b_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; uint8_t v___x_6_; 
lean_inc_ref(v_cl_1_);
v___x_4_ = lean_apply_1(v_cl_1_, v_a_3_);
v___x_5_ = lean_apply_1(v_cl_1_, v_b_2_);
v___x_6_ = lean_nat_dec_eq(v___x_4_, v___x_5_);
lean_dec(v___x_5_);
lean_dec(v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0___boxed(lean_object* v_cl_7_, lean_object* v_b_8_, lean_object* v_a_9_){
_start:
{
uint8_t v_res_10_; lean_object* v_r_11_; 
v_res_10_ = lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0(v_cl_7_, v_b_8_, v_a_9_);
v_r_11_ = lean_box(v_res_10_);
return v_r_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___redArg(lean_object* v_cl_12_, lean_object* v_b_13_){
_start:
{
lean_object* v___f_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
lean_inc(v_b_13_);
v___f_14_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_rk___redArg___lam__0___boxed), 3, 2);
lean_closure_set(v___f_14_, 0, v_cl_12_);
lean_closure_set(v___f_14_, 1, v_b_13_);
v___x_15_ = l_List_range(v_b_13_);
v___x_16_ = lp_mathlib_Multiset_filter___redArg(v___f_14_, v___x_15_);
v___x_17_ = l_List_lengthTR___redArg(v___x_16_);
lean_dec(v___x_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk(lean_object* v_N_18_, lean_object* v_cl_19_, lean_object* v_b_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_RatesGen_rk___redArg(v_cl_19_, v_b_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_rk___boxed(lean_object* v_N_22_, lean_object* v_cl_23_, lean_object* v_b_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_RatesGen_rk(v_N_22_, v_cl_23_, v_b_24_);
lean_dec(v_N_22_);
return v_res_25_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_TailChol(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_TailRank(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_TailChol(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
