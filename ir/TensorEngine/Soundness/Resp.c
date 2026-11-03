// Lean compiler output
// Module: TensorEngine.Soundness.Resp
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.OddGauss public import TensorEngine.Proofs.Programs.Stability.Tail public import TensorEngine.Proofs.Programs.Training.Adam public import TensorEngine.Soundness.Act public import TensorEngine.Soundness.GradBasic public import TensorEngine.Soundness.Vec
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK___lam__0(lean_object* v_r_1_, lean_object* v_x_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___f_6_; 
lean_inc(v_a_3_);
v___x_4_ = lean_apply_1(v_r_1_, v_a_3_);
v___x_5_ = lean_apply_1(v_x_2_, v_a_3_);
v___f_6_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_6_, 0, v___x_4_);
lean_closure_set(v___f_6_, 1, v___x_5_);
return v___f_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK(lean_object* v_k_7_, lean_object* v_d_8_, lean_object* v_S_9_, lean_object* v_r_10_){
_start:
{
lean_object* v_x_11_; lean_object* v_c_12_; lean_object* v___f_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; uint8_t v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___f_24_; 
v_x_11_ = lean_ctor_get(v_S_9_, 0);
lean_inc(v_x_11_);
v_c_12_ = lean_ctor_get(v_S_9_, 3);
lean_inc(v_c_12_);
lean_dec_ref(v_S_9_);
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_hRowK___lam__0), 3, 2);
lean_closure_set(v___f_13_, 0, v_r_10_);
lean_closure_set(v___f_13_, 1, v_x_11_);
v___x_14_ = lean_unsigned_to_nat(1u);
v___x_15_ = lean_nat_add(v_k_7_, v___x_14_);
v___x_16_ = lean_unsigned_to_nat(0u);
v___x_17_ = lean_nat_mod(v___x_16_, v___x_15_);
lean_dec(v___x_15_);
v___x_18_ = 0;
v___x_19_ = lean_box(v___x_18_);
v___x_20_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_20_, 0, v___x_17_);
lean_ctor_set(v___x_20_, 1, v___x_19_);
v___x_21_ = lean_apply_1(v_c_12_, v___x_20_);
v___x_22_ = l_List_finRange(v_d_8_);
v___x_23_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_22_, v___f_13_);
v___f_24_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_24_, 0, v___x_21_);
lean_closure_set(v___f_24_, 1, v___x_23_);
return v___f_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_hRowK___boxed(lean_object* v_k_25_, lean_object* v_d_26_, lean_object* v_S_27_, lean_object* v_r_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Soundness_hRowK(v_k_25_, v_d_26_, v_S_27_, v_r_28_);
lean_dec(v_k_25_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0(lean_object* v_S_30_, lean_object* v_k_31_, lean_object* v_a_32_){
_start:
{
lean_object* v_x_33_; lean_object* v_c_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; uint8_t v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; 
v_x_33_ = lean_ctor_get(v_S_30_, 0);
lean_inc(v_x_33_);
v_c_34_ = lean_ctor_get(v_S_30_, 3);
lean_inc(v_c_34_);
lean_dec_ref(v_S_30_);
v___x_35_ = lean_unsigned_to_nat(1u);
v___x_36_ = lean_nat_add(v_k_31_, v___x_35_);
v___x_37_ = lean_unsigned_to_nat(0u);
v___x_38_ = lean_nat_mod(v___x_37_, v___x_36_);
lean_dec(v___x_36_);
v___x_39_ = 0;
v___x_40_ = lean_box(v___x_39_);
v___x_41_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_41_, 0, v___x_38_);
lean_ctor_set(v___x_41_, 1, v___x_40_);
v___x_42_ = lean_apply_1(v_c_34_, v___x_41_);
v___x_43_ = lean_apply_1(v_x_33_, v_a_32_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___x_42_);
lean_closure_set(v___f_44_, 1, v___x_43_);
return v___f_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0___boxed(lean_object* v_S_45_, lean_object* v_k_46_, lean_object* v_a_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0(v_S_45_, v_k_46_, v_a_47_);
lean_dec(v_k_46_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef(lean_object* v_k_49_, lean_object* v_d_50_, lean_object* v_S_51_, lean_object* v_i_52_){
_start:
{
lean_object* v___f_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___lam__0___boxed), 3, 2);
lean_closure_set(v___f_53_, 0, v_S_51_);
lean_closure_set(v___f_53_, 1, v_k_49_);
v___x_54_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_55_ = lp_mathlib_Fin_snoc___redArg(v_d_50_, v___f_53_, v___x_54_, v_i_52_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef___boxed(lean_object* v_k_56_, lean_object* v_d_57_, lean_object* v_S_58_, lean_object* v_i_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine___private_TensorEngine_Soundness_Resp_0__TensorEngine_Soundness_hCoef(v_k_56_, v_d_57_, v_S_58_, v_i_59_);
lean_dec(v_d_57_);
return v_res_60_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Adam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Act(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GradBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Vec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Resp(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Adam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Act(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GradBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Vec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
