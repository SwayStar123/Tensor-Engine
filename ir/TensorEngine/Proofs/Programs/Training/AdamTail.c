// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Training.AdamTail
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt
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
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0(lean_object* v_q_1_, lean_object* v_00_u03b2_u2081_2_, lean_object* v_00_u03b8_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
v___x_5_ = lean_nat_sub(v_q_1_, v_j_4_);
v___x_6_ = lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(v___x_5_, v_00_u03b2_u2081_2_);
lean_dec(v___x_5_);
v___x_7_ = lean_apply_1(v_00_u03b8_3_, v_j_4_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0___boxed(lean_object* v_q_9_, lean_object* v_00_u03b2_u2081_10_, lean_object* v_00_u03b8_11_, lean_object* v_j_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0(v_q_9_, v_00_u03b2_u2081_10_, v_00_u03b8_11_, v_j_12_);
lean_dec(v_q_9_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0(lean_object* v_s_15_){
_start:
{
lean_object* v___f_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___f_16_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0___closed__0));
v___x_17_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_18_ = l_List_foldrTR___redArg(v___f_16_, v___x_17_, v_s_15_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0___redArg(lean_object* v_s_19_, lean_object* v_f_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_21_ = lp_mathlib_Multiset_map___redArg(v_f_20_, v_s_19_);
v___x_22_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0_spec__0(v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailP(lean_object* v_00_u03b2_u2081_23_, lean_object* v_00_u03b8_24_, lean_object* v_q_25_){
_start:
{
lean_object* v___f_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
lean_inc(v_q_25_);
v___f_26_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Training_tailP___lam__0___boxed), 4, 3);
lean_closure_set(v___f_26_, 0, v_q_25_);
lean_closure_set(v___f_26_, 1, v_00_u03b2_u2081_23_);
lean_closure_set(v___f_26_, 2, v_00_u03b8_24_);
v___x_27_ = lean_unsigned_to_nat(1u);
v___x_28_ = lean_nat_add(v_q_25_, v___x_27_);
lean_dec(v_q_25_);
v___x_29_ = l_List_range(v___x_28_);
v___x_30_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0___redArg(v___x_29_, v___f_26_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0(lean_object* v_00_u03b9_31_, lean_object* v_s_32_, lean_object* v_f_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0___redArg(v_s_32_, v_f_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0(lean_object* v_00_u03b2_u2082_35_, lean_object* v_q_36_, lean_object* v_00_u03b8_37_, lean_object* v_j_38_){
_start:
{
lean_object* v___x_39_; lean_object* v___f_40_; lean_object* v___f_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___f_48_; 
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_inc(v_00_u03b2_u2082_35_);
v___f_40_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_40_, 0, v_00_u03b2_u2082_35_);
v___f_41_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_41_, 0, v___x_39_);
lean_closure_set(v___f_41_, 1, v___f_40_);
v___x_42_ = lean_nat_sub(v_q_36_, v_j_38_);
v___x_43_ = lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(v___x_42_, v_00_u03b2_u2082_35_);
lean_dec(v___x_42_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___f_41_);
lean_closure_set(v___f_44_, 1, v___x_43_);
v___x_45_ = lean_apply_1(v_00_u03b8_37_, v_j_38_);
v___x_46_ = lean_unsigned_to_nat(2u);
v___x_47_ = lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(v___x_46_, v___x_45_);
v___f_48_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_48_, 0, v___f_44_);
lean_closure_set(v___f_48_, 1, v___x_47_);
return v___f_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0___boxed(lean_object* v_00_u03b2_u2082_49_, lean_object* v_q_50_, lean_object* v_00_u03b8_51_, lean_object* v_j_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0(v_00_u03b2_u2082_49_, v_q_50_, v_00_u03b8_51_, v_j_52_);
lean_dec(v_q_50_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_tailD(lean_object* v_00_u03b2_u2082_54_, lean_object* v_00_u03b8_55_, lean_object* v_q_56_){
_start:
{
lean_object* v___f_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
lean_inc(v_q_56_);
v___f_57_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Training_tailD___lam__0___boxed), 4, 3);
lean_closure_set(v___f_57_, 0, v_00_u03b2_u2082_54_);
lean_closure_set(v___f_57_, 1, v_q_56_);
lean_closure_set(v___f_57_, 2, v_00_u03b8_55_);
v___x_58_ = lean_unsigned_to_nat(1u);
v___x_59_ = lean_nat_add(v_q_56_, v___x_58_);
lean_dec(v_q_56_);
v___x_60_ = l_List_range(v___x_59_);
v___x_61_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Training_tailP_spec__0___redArg(v___x_60_, v___f_57_);
return v___x_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_AdamTail(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
