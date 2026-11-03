// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Apriori.Newcoord
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Apriori.Cancel public import TensorEngine.Proofs.Programs.Univ.Apriori.Count public import TensorEngine.Proofs.Programs.Univ.Apriori.Program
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
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0(lean_object* v_n_1_, lean_object* v_a_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; uint8_t v___x_5_; 
v___x_4_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_4_, 0, v_n_1_);
lean_inc_ref(v___x_4_);
v___x_5_ = l_instDecidableEqProd___redArg(v___x_4_, v___x_4_, v_a_2_, v_b_3_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0___boxed(lean_object* v_n_6_, lean_object* v_a_7_, lean_object* v_b_8_){
_start:
{
uint8_t v_res_9_; lean_object* v_r_10_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0(v_n_6_, v_a_7_, v_b_8_);
v_r_10_ = lean_box(v_res_9_);
return v_r_10_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1(lean_object* v_M_11_, lean_object* v_f_12_, lean_object* v_00_u03ba_13_, lean_object* v___f_14_, lean_object* v_e_15_, lean_object* v_a_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; uint8_t v___x_20_; 
v___x_17_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_17_, 0, v_M_11_);
v___x_18_ = lean_apply_1(v_f_12_, v_a_16_);
v___x_19_ = lean_apply_1(v_00_u03ba_13_, v___x_18_);
v___x_20_ = l_instDecidableEqProd___redArg(v___x_17_, v___f_14_, v___x_19_, v_e_15_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1___boxed(lean_object* v_M_21_, lean_object* v_f_22_, lean_object* v_00_u03ba_23_, lean_object* v___f_24_, lean_object* v_e_25_, lean_object* v_a_26_){
_start:
{
uint8_t v_res_27_; lean_object* v_r_28_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1(v_M_21_, v_f_22_, v_00_u03ba_23_, v___f_24_, v_e_25_, v_a_26_);
v_r_28_ = lean_box(v_res_27_);
return v_r_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_monoExp(lean_object* v_M_29_, lean_object* v_n_30_, lean_object* v_q_31_, lean_object* v_00_u03ba_32_, lean_object* v_f_33_, lean_object* v_e_34_){
_start:
{
lean_object* v___f_35_; lean_object* v___f_36_; lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___f_35_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__0___boxed), 3, 1);
lean_closure_set(v___f_35_, 0, v_n_30_);
v___f_36_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_monoExp___lam__1___boxed), 6, 5);
lean_closure_set(v___f_36_, 0, v_M_29_);
lean_closure_set(v___f_36_, 1, v_f_33_);
lean_closure_set(v___f_36_, 2, v_00_u03ba_32_);
lean_closure_set(v___f_36_, 3, v___f_35_);
lean_closure_set(v___f_36_, 4, v_e_34_);
v___x_37_ = l_List_finRange(v_q_31_);
v___x_38_ = lp_mathlib_Multiset_filter___redArg(v___f_36_, v___x_37_);
v___x_39_ = l_List_lengthTR___redArg(v___x_38_);
lean_dec(v___x_38_);
return v___x_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Cancel(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Count(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Newcoord(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Cancel(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Count(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
