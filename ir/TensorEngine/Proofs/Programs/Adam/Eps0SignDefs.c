// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.Eps0SignDefs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.Eps0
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_sgD0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_sgD0(lean_object* v_c_1_, lean_object* v_u_2_, lean_object* v_m_3_){
_start:
{
lean_object* v_dact_4_; lean_object* v_dl_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___f_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___f_15_; 
v_dact_4_ = lean_ctor_get(v_c_1_, 1);
lean_inc(v_dact_4_);
v_dl_5_ = lean_ctor_get(v_c_1_, 2);
lean_inc(v_dl_5_);
lean_dec_ref(v_c_1_);
v___x_6_ = lean_unsigned_to_nat(3u);
v___x_7_ = lean_apply_1(v_m_3_, v___x_6_);
v___x_8_ = lean_apply_1(v_dl_5_, v___x_7_);
v___x_9_ = lean_unsigned_to_nat(1u);
lean_inc(v_u_2_);
v___x_10_ = lean_apply_1(v_u_2_, v___x_9_);
v___f_11_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_11_, 0, v___x_8_);
lean_closure_set(v___f_11_, 1, v___x_10_);
v___x_12_ = lean_unsigned_to_nat(2u);
v___x_13_ = lean_apply_1(v_u_2_, v___x_12_);
v___x_14_ = lean_apply_1(v_dact_4_, v___x_13_);
v___f_15_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_15_, 0, v___f_11_);
lean_closure_set(v___f_15_, 1, v___x_14_);
return v___f_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_26_, lean_object* v_h__1_27_, lean_object* v_h__2_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(v_x_26_, v_h__1_27_, v_h__2_28_);
lean_dec(v_x_26_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_h__1_32_, lean_object* v_h__2_33_){
_start:
{
lean_object* v_zero_34_; uint8_t v_isZero_35_; 
v_zero_34_ = lean_unsigned_to_nat(0u);
v_isZero_35_ = lean_nat_dec_eq(v_x_31_, v_zero_34_);
if (v_isZero_35_ == 1)
{
lean_object* v___x_36_; lean_object* v___x_37_; 
lean_dec(v_h__2_33_);
v___x_36_ = lean_box(0);
v___x_37_ = lean_apply_1(v_h__1_32_, v___x_36_);
return v___x_37_;
}
else
{
lean_object* v_one_38_; lean_object* v_n_39_; lean_object* v___x_40_; 
lean_dec(v_h__1_32_);
v_one_38_ = lean_unsigned_to_nat(1u);
v_n_39_ = lean_nat_sub(v_x_31_, v_one_38_);
v___x_40_ = lean_apply_1(v_h__2_33_, v_n_39_);
return v___x_40_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object* v_motive_41_, lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(v_motive_41_, v_x_42_, v_h__1_43_, v_h__2_44_);
lean_dec(v_x_42_);
return v_res_45_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0SignDefs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
