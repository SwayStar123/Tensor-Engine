// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Bridge3
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.Basic public import TensorEngine.Proofs.RuleCheck.Backward public import TensorEngine.Proofs.RuleCheck.Backward2 public import TensorEngine.Proofs.RuleCheck.Backward3Rule public import TensorEngine.Proofs.RuleCheck.Bridge2 public import TensorEngine.Proofs.RuleCheck.Bridge3Basic public import TensorEngine.Proofs.RuleCheck.Bridge3Rule public import TensorEngine.Proofs.RuleCheck.PerOp6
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
lean_object* lp_TensorEngine_TensorEngine_Rules_backward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_BOp_node(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_BOp_node_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_BOp_node_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_bcontrib_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_bcontrib_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0(lean_object* v_op_3_, lean_object* v_xs_4_, lean_object* v_p_5_, lean_object* v_factor_6_, lean_object* v_a_7_, lean_object* v_g_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_9_ = lean_box(0);
v___x_10_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0___closed__0));
v___x_11_ = lp_TensorEngine_TensorEngine_Rules_backward(v_op_3_, v_xs_4_, v_g_8_, v_p_5_, v_factor_6_, v_a_7_, v___x_10_);
if (lean_obj_tag(v___x_11_) == 0)
{
lean_dec_ref_known(v___x_11_, 1);
return v___x_9_;
}
else
{
lean_object* v_a_12_; lean_object* v_fst_13_; 
v_a_12_ = lean_ctor_get(v___x_11_, 0);
lean_inc(v_a_12_);
lean_dec_ref_known(v___x_11_, 1);
v_fst_13_ = lean_ctor_get(v_a_12_, 0);
lean_inc(v_fst_13_);
lean_dec(v_a_12_);
return v_fst_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_BOp_node(lean_object* v_b_14_){
_start:
{
lean_object* v_op_15_; lean_object* v_inputs_16_; lean_object* v_output_17_; lean_object* v_xs_18_; lean_object* v_p_19_; lean_object* v_factor_20_; lean_object* v_a_21_; lean_object* v___f_22_; lean_object* v___x_23_; 
v_op_15_ = lean_ctor_get(v_b_14_, 0);
lean_inc_ref(v_op_15_);
v_inputs_16_ = lean_ctor_get(v_b_14_, 1);
lean_inc(v_inputs_16_);
v_output_17_ = lean_ctor_get(v_b_14_, 2);
lean_inc(v_output_17_);
v_xs_18_ = lean_ctor_get(v_b_14_, 3);
lean_inc(v_xs_18_);
v_p_19_ = lean_ctor_get(v_b_14_, 4);
lean_inc(v_p_19_);
v_factor_20_ = lean_ctor_get(v_b_14_, 5);
lean_inc(v_factor_20_);
v_a_21_ = lean_ctor_get(v_b_14_, 6);
lean_inc_ref(v_a_21_);
lean_dec_ref(v_b_14_);
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_BOp_node___lam__0), 6, 5);
lean_closure_set(v___f_22_, 0, v_op_15_);
lean_closure_set(v___f_22_, 1, v_xs_18_);
lean_closure_set(v___f_22_, 2, v_p_19_);
lean_closure_set(v___f_22_, 3, v_factor_20_);
lean_closure_set(v___f_22_, 4, v_a_21_);
v___x_23_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_23_, 0, v_inputs_16_);
lean_ctor_set(v___x_23_, 1, v_output_17_);
lean_ctor_set(v___x_23_, 2, v___f_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_BOp_node_match__1_splitter___redArg(lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_){
_start:
{
if (lean_obj_tag(v_x_24_) == 0)
{
lean_object* v_a_27_; lean_object* v___x_28_; 
lean_dec(v_h__1_25_);
v_a_27_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_a_27_);
lean_dec_ref_known(v_x_24_, 1);
v___x_28_ = lean_apply_1(v_h__2_26_, v_a_27_);
return v___x_28_;
}
else
{
lean_object* v_a_29_; lean_object* v_fst_30_; lean_object* v_snd_31_; lean_object* v___x_32_; 
lean_dec(v_h__2_26_);
v_a_29_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_a_29_);
lean_dec_ref_known(v_x_24_, 1);
v_fst_30_ = lean_ctor_get(v_a_29_, 0);
lean_inc(v_fst_30_);
v_snd_31_ = lean_ctor_get(v_a_29_, 1);
lean_inc(v_snd_31_);
lean_dec(v_a_29_);
v___x_32_ = lean_apply_2(v_h__1_25_, v_fst_30_, v_snd_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_BOp_node_match__1_splitter(lean_object* v_motive_33_, lean_object* v_x_34_, lean_object* v_h__1_35_, lean_object* v_h__2_36_){
_start:
{
if (lean_obj_tag(v_x_34_) == 0)
{
lean_object* v_a_37_; lean_object* v___x_38_; 
lean_dec(v_h__1_35_);
v_a_37_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_a_37_);
lean_dec_ref_known(v_x_34_, 1);
v___x_38_ = lean_apply_1(v_h__2_36_, v_a_37_);
return v___x_38_;
}
else
{
lean_object* v_a_39_; lean_object* v_fst_40_; lean_object* v_snd_41_; lean_object* v___x_42_; 
lean_dec(v_h__2_36_);
v_a_39_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_a_39_);
lean_dec_ref_known(v_x_34_, 1);
v_fst_40_ = lean_ctor_get(v_a_39_, 0);
lean_inc(v_fst_40_);
v_snd_41_ = lean_ctor_get(v_a_39_, 1);
lean_inc(v_snd_41_);
lean_dec(v_a_39_);
v___x_42_ = lean_apply_2(v_h__1_35_, v_fst_40_, v_snd_41_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_bcontrib_match__3_splitter___redArg(lean_object* v_x_43_, lean_object* v_h__1_44_, lean_object* v_h__2_45_){
_start:
{
if (lean_obj_tag(v_x_43_) == 0)
{
lean_object* v___x_46_; lean_object* v___x_47_; 
lean_dec(v_h__2_45_);
v___x_46_ = lean_box(0);
v___x_47_ = lean_apply_1(v_h__1_44_, v___x_46_);
return v___x_47_;
}
else
{
lean_object* v_val_48_; lean_object* v___x_49_; 
lean_dec(v_h__1_44_);
v_val_48_ = lean_ctor_get(v_x_43_, 0);
lean_inc(v_val_48_);
lean_dec_ref_known(v_x_43_, 1);
v___x_49_ = lean_apply_1(v_h__2_45_, v_val_48_);
return v___x_49_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Bridge3_0__TensorEngine_Rules_bcontrib_match__3_splitter(lean_object* v_motive_50_, lean_object* v_x_51_, lean_object* v_h__1_52_, lean_object* v_h__2_53_){
_start:
{
if (lean_obj_tag(v_x_51_) == 0)
{
lean_object* v___x_54_; lean_object* v___x_55_; 
lean_dec(v_h__2_53_);
v___x_54_ = lean_box(0);
v___x_55_ = lean_apply_1(v_h__1_52_, v___x_54_);
return v___x_55_;
}
else
{
lean_object* v_val_56_; lean_object* v___x_57_; 
lean_dec(v_h__1_52_);
v_val_56_ = lean_ctor_get(v_x_51_, 0);
lean_inc(v_val_56_);
lean_dec_ref_known(v_x_51_, 1);
v___x_57_ = lean_apply_1(v_h__2_53_, v_val_56_);
return v___x_57_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward3Rule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge3Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge3Rule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge3(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward3Rule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge3Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Bridge3Rule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
