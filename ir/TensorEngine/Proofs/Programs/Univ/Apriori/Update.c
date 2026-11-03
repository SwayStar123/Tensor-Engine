// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Apriori.Update
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Apriori.Deriv public import TensorEngine.Proofs.Programs.Univ.Laws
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
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC___lam__0(lean_object* v_m_1_, lean_object* v_j_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_apply_1(v_m_1_, v_j_2_);
v___x_4_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC(lean_object* v_m_5_, lean_object* v_D_6_){
_start:
{
lean_object* v___f_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___f_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_momC___lam__0), 2, 1);
lean_closure_set(v___f_7_, 0, v_m_5_);
v___x_8_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_9_ = lean_unsigned_to_nat(4u);
v___x_10_ = lean_nat_mul(v___x_9_, v_D_6_);
v___x_11_ = lean_unsigned_to_nat(1u);
v___x_12_ = lean_nat_add(v___x_10_, v___x_11_);
lean_dec(v___x_10_);
v___x_13_ = l_List_range(v___x_12_);
v___x_14_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_13_, v___f_7_);
v___f_15_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_15_, 0, v___x_8_);
lean_closure_set(v___f_15_, 1, v___x_14_);
v___x_16_ = lean_unsigned_to_nat(2u);
v___x_17_ = lean_nat_mul(v___x_16_, v_D_6_);
v___x_18_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_17_, v___f_15_);
lean_dec(v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_momC___boxed(lean_object* v_m_19_, lean_object* v_D_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_Univ_momC(v_m_19_, v_D_20_);
lean_dec(v_D_20_);
return v_res_21_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Laws(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Update(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Laws(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
