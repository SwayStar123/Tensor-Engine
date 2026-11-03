// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Apriori.Deriv
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.Deriv.Pi public import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Function_update___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0(lean_object* v_n_1_, lean_object* v_a_2_, lean_object* v_b_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0___boxed(lean_object* v_n_6_, lean_object* v_a_7_, lean_object* v_b_8_){
_start:
{
uint8_t v_res_9_; lean_object* v_r_10_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0(v_n_6_, v_a_7_, v_b_8_);
v_r_10_ = lean_box(v_res_9_);
return v_r_10_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1(lean_object* v_M_11_, lean_object* v___f_12_, lean_object* v_a_13_, lean_object* v_b_14_){
_start:
{
lean_object* v___x_15_; uint8_t v___x_16_; 
v___x_15_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_15_, 0, v_M_11_);
v___x_16_ = l_instDecidableEqProd___redArg(v___x_15_, v___f_12_, v_a_13_, v_b_14_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1___boxed(lean_object* v_M_17_, lean_object* v___f_18_, lean_object* v_a_19_, lean_object* v_b_20_){
_start:
{
uint8_t v_res_21_; lean_object* v_r_22_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1(v_M_17_, v___f_18_, v_a_19_, v_b_20_);
v_r_22_ = lean_box(v_res_21_);
return v_r_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt(lean_object* v_M_23_, lean_object* v_n_24_, lean_object* v_00_u03b3_25_, lean_object* v_00_u03b8_26_, lean_object* v_W_27_, lean_object* v_a_28_){
_start:
{
lean_object* v___f_29_; lean_object* v___f_30_; lean_object* v___x_31_; lean_object* v___f_32_; lean_object* v___x_33_; 
v___f_29_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__0___boxed), 3, 1);
lean_closure_set(v___f_29_, 0, v_n_24_);
v___f_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt___lam__1___boxed), 4, 2);
lean_closure_set(v___f_30_, 0, v_M_23_);
lean_closure_set(v___f_30_, 1, v___f_29_);
lean_inc(v_W_27_);
lean_inc_ref(v_00_u03b3_25_);
v___x_31_ = lean_apply_1(v_W_27_, v_00_u03b3_25_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v_00_u03b8_26_);
lean_closure_set(v___f_32_, 1, v___x_31_);
v___x_33_ = lp_mathlib_Function_update___redArg(v___f_30_, v_W_27_, v_00_u03b3_25_, v___f_32_, v_a_28_);
lean_dec_ref(v___f_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter___redArg(lean_object* v_x_34_, lean_object* v_x_35_, lean_object* v_h__1_36_, lean_object* v_h__2_37_){
_start:
{
if (lean_obj_tag(v_x_34_) == 0)
{
lean_object* v___x_38_; 
lean_dec(v_h__2_37_);
v___x_38_ = lean_apply_1(v_h__1_36_, v_x_35_);
return v___x_38_;
}
else
{
lean_object* v_head_39_; lean_object* v_tail_40_; lean_object* v___x_41_; 
lean_dec(v_h__1_36_);
v_head_39_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_head_39_);
v_tail_40_ = lean_ctor_get(v_x_34_, 1);
lean_inc(v_tail_40_);
lean_dec_ref_known(v_x_34_, 2);
v___x_41_ = lean_apply_3(v_h__2_37_, v_head_39_, v_tail_40_, v_x_35_);
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter(lean_object* v_M_42_, lean_object* v_n_43_, lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
if (lean_obj_tag(v_x_45_) == 0)
{
lean_object* v___x_49_; 
lean_dec(v_h__2_48_);
v___x_49_ = lean_apply_1(v_h__1_47_, v_x_46_);
return v___x_49_;
}
else
{
lean_object* v_head_50_; lean_object* v_tail_51_; lean_object* v___x_52_; 
lean_dec(v_h__1_47_);
v_head_50_ = lean_ctor_get(v_x_45_, 0);
lean_inc(v_head_50_);
v_tail_51_ = lean_ctor_get(v_x_45_, 1);
lean_inc(v_tail_51_);
lean_dec_ref_known(v_x_45_, 2);
v___x_52_ = lean_apply_3(v_h__2_48_, v_head_50_, v_tail_51_, v_x_46_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter___boxed(lean_object* v_M_53_, lean_object* v_n_54_, lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_x_57_, lean_object* v_h__1_58_, lean_object* v_h__2_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv_0__TensorEngine_Programs_Univ_spd_match__1_splitter(v_M_53_, v_n_54_, v_motive_55_, v_x_56_, v_x_57_, v_h__1_58_, v_h__2_59_);
lean_dec(v_n_54_);
lean_dec(v_M_53_);
return v_res_60_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Pi(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_PolyOps(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Deriv(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Pi(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_PolyOps(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
