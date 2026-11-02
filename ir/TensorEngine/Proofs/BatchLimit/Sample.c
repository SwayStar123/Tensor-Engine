// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.Sample
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.OpsReal public import TensorEngine.Proofs.Programs.Fibers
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_netH1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_netH1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1_spec__2(lean_object* v_f_1_, lean_object* v_x_2_, lean_object* v_x_3_){
_start:
{
if (lean_obj_tag(v_x_3_) == 0)
{
lean_dec(v_f_1_);
return v_x_2_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
v_head_4_ = lean_ctor_get(v_x_3_, 0);
lean_inc(v_head_4_);
v_tail_5_ = lean_ctor_get(v_x_3_, 1);
lean_inc(v_tail_5_);
lean_dec_ref_known(v_x_3_, 2);
lean_inc(v_f_1_);
v___x_6_ = lean_apply_1(v_f_1_, v_head_4_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v_x_2_);
lean_closure_set(v___f_7_, 1, v___x_6_);
v_x_2_ = v___f_7_;
v_x_3_ = v_tail_5_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1(lean_object* v_n_9_, lean_object* v_f_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_12_ = l_List_finRange(v_n_9_);
v___x_13_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1_spec__2(v_f_10_, v___x_11_, v___x_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0___lam__0(lean_object* v_w_14_, lean_object* v_x_15_, lean_object* v_j_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___f_19_; 
lean_inc(v_j_16_);
v___x_17_ = lean_apply_1(v_w_14_, v_j_16_);
v___x_18_ = lean_apply_1(v_x_15_, v_j_16_);
v___f_19_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_19_, 0, v___x_17_);
lean_closure_set(v___f_19_, 1, v___x_18_);
return v___f_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0(lean_object* v_n_20_, lean_object* v_w_21_, lean_object* v_x_22_){
_start:
{
lean_object* v___f_23_; lean_object* v___x_24_; 
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_23_, 0, v_w_21_);
lean_closure_set(v___f_23_, 1, v_x_22_);
v___x_24_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0_spec__1(v_n_20_, v___f_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___redArg(lean_object* v_n_25_, lean_object* v_factor_26_, lean_object* v_w_27_, lean_object* v_x_28_, lean_object* v_i_29_){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; 
v___x_30_ = lean_apply_1(v_w_27_, v_i_29_);
v___x_31_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0_spec__0(v_n_25_, v___x_30_, v_x_28_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_31_);
lean_closure_set(v___f_32_, 1, v_factor_26_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_netH1(lean_object* v_n_33_, lean_object* v_d_34_, lean_object* v_U_35_, lean_object* v_x_36_, lean_object* v_a_37_){
_start:
{
lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_38_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_39_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___redArg(v_d_34_, v___x_38_, v_U_35_, v_x_36_, v_a_37_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_netH1___boxed(lean_object* v_n_40_, lean_object* v_d_41_, lean_object* v_U_42_, lean_object* v_x_43_, lean_object* v_a_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_BatchLimit_netH1(v_n_40_, v_d_41_, v_U_42_, v_x_43_, v_a_44_);
lean_dec(v_n_40_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0(lean_object* v_m_46_, lean_object* v_n_47_, lean_object* v_factor_48_, lean_object* v_w_49_, lean_object* v_x_50_, lean_object* v_i_51_){
_start:
{
lean_object* v___x_52_; 
v___x_52_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___redArg(v_n_47_, v_factor_48_, v_w_49_, v_x_50_, v_i_51_);
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0___boxed(lean_object* v_m_53_, lean_object* v_n_54_, lean_object* v_factor_55_, lean_object* v_w_56_, lean_object* v_x_57_, lean_object* v_i_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_BatchLimit_netH1_spec__0(v_m_53_, v_n_54_, v_factor_55_, v_w_56_, v_x_57_, v_i_58_);
lean_dec(v_m_53_);
return v_res_59_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Fibers(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Sample(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Fibers(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
