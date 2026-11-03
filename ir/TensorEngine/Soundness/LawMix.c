// Lean compiler output
// Module: TensorEngine.Soundness.LawMix
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Constructions.Pi public import TensorEngine.Soundness.GaussLayerK public import TensorEngine.Soundness.RunExact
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
lean_object* lp_mathlib_Function_update___at___00OrderedFinpartition_extendMiddle_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Soundness_hidSplit(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Soundness_hidAsm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_redraw(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_redraw___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_redraw(lean_object* v_k_1_, lean_object* v_d_2_, lean_object* v_n_3_, lean_object* v_m_4_, lean_object* v_z_5_, lean_object* v_b_6_, lean_object* v_a_7_){
_start:
{
lean_object* v___x_8_; lean_object* v_toFun_9_; lean_object* v___x_10_; lean_object* v_fst_11_; lean_object* v___x_12_; 
lean_inc(v_m_4_);
lean_inc(v_k_1_);
v___x_8_ = lp_TensorEngine_TensorEngine_Soundness_hidSplit(v_k_1_, v_d_2_, v_n_3_, v_m_4_);
v_toFun_9_ = lean_ctor_get(v___x_8_, 0);
lean_inc(v_toFun_9_);
lean_dec_ref(v___x_8_);
v___x_10_ = lean_apply_1(v_toFun_9_, v_z_5_);
v_fst_11_ = lean_ctor_get(v___x_10_, 0);
lean_inc(v_fst_11_);
lean_dec_ref(v___x_10_);
v___x_12_ = lp_TensorEngine_TensorEngine_Soundness_hidAsm(v_k_1_, v_d_2_, v_n_3_, v_m_4_, v_fst_11_, v_b_6_, v_a_7_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_redraw___boxed(lean_object* v_k_13_, lean_object* v_d_14_, lean_object* v_n_15_, lean_object* v_m_16_, lean_object* v_z_17_, lean_object* v_b_18_, lean_object* v_a_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Soundness_redraw(v_k_13_, v_d_14_, v_n_15_, v_m_16_, v_z_17_, v_b_18_, v_a_19_);
lean_dec(v_n_15_);
lean_dec(v_d_14_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resW(lean_object* v_k_21_, lean_object* v_d_22_, lean_object* v_n_23_, lean_object* v_J_24_, lean_object* v_p_25_){
_start:
{
lean_object* v_fst_26_; lean_object* v_snd_27_; lean_object* v_fst_28_; lean_object* v_snd_29_; lean_object* v___x_31_; uint8_t v_isShared_32_; uint8_t v_isSharedCheck_37_; 
v_fst_26_ = lean_ctor_get(v_p_25_, 0);
lean_inc(v_fst_26_);
v_snd_27_ = lean_ctor_get(v_p_25_, 1);
lean_inc(v_snd_27_);
lean_dec_ref(v_p_25_);
v_fst_28_ = lean_ctor_get(v_fst_26_, 0);
v_snd_29_ = lean_ctor_get(v_fst_26_, 1);
v_isSharedCheck_37_ = !lean_is_exclusive(v_fst_26_);
if (v_isSharedCheck_37_ == 0)
{
v___x_31_ = v_fst_26_;
v_isShared_32_ = v_isSharedCheck_37_;
goto v_resetjp_30_;
}
else
{
lean_inc(v_snd_29_);
lean_inc(v_fst_28_);
lean_dec(v_fst_26_);
v___x_31_ = lean_box(0);
v_isShared_32_ = v_isSharedCheck_37_;
goto v_resetjp_30_;
}
v_resetjp_30_:
{
lean_object* v___x_33_; lean_object* v___x_35_; 
v___x_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_redraw___boxed), 7, 6);
lean_closure_set(v___x_33_, 0, v_k_21_);
lean_closure_set(v___x_33_, 1, v_d_22_);
lean_closure_set(v___x_33_, 2, v_n_23_);
lean_closure_set(v___x_33_, 3, v_J_24_);
lean_closure_set(v___x_33_, 4, v_fst_28_);
lean_closure_set(v___x_33_, 5, v_snd_27_);
if (v_isShared_32_ == 0)
{
lean_ctor_set(v___x_31_, 0, v___x_33_);
v___x_35_ = v___x_31_;
goto v_reusejp_34_;
}
else
{
lean_object* v_reuseFailAlloc_36_; 
v_reuseFailAlloc_36_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_36_, 0, v___x_33_);
lean_ctor_set(v_reuseFailAlloc_36_, 1, v_snd_29_);
v___x_35_ = v_reuseFailAlloc_36_;
goto v_reusejp_34_;
}
v_reusejp_34_:
{
return v___x_35_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0(lean_object* v_snd_38_, lean_object* v_J_39_, lean_object* v_snd_40_, lean_object* v___y_41_, lean_object* v___y_42_, lean_object* v___y_43_){
_start:
{
lean_object* v___x_34__overap_44_; lean_object* v___x_45_; 
v___x_34__overap_44_ = lp_mathlib_Function_update___at___00OrderedFinpartition_extendMiddle_spec__0___redArg(v_snd_38_, v_J_39_, v_snd_40_, v___y_41_);
v___x_45_ = lean_apply_2(v___x_34__overap_44_, v___y_42_, v___y_43_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0___boxed(lean_object* v_snd_46_, lean_object* v_J_47_, lean_object* v_snd_48_, lean_object* v___y_49_, lean_object* v___y_50_, lean_object* v___y_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0(v_snd_46_, v_J_47_, v_snd_48_, v___y_49_, v___y_50_, v___y_51_);
lean_dec(v_snd_48_);
lean_dec(v_J_47_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___redArg(lean_object* v_J_53_, lean_object* v_p_54_){
_start:
{
lean_object* v_fst_55_; lean_object* v_snd_56_; lean_object* v_fst_57_; lean_object* v_snd_58_; lean_object* v___x_60_; uint8_t v_isShared_61_; uint8_t v_isSharedCheck_66_; 
v_fst_55_ = lean_ctor_get(v_p_54_, 0);
lean_inc(v_fst_55_);
v_snd_56_ = lean_ctor_get(v_p_54_, 1);
lean_inc(v_snd_56_);
lean_dec_ref(v_p_54_);
v_fst_57_ = lean_ctor_get(v_fst_55_, 0);
v_snd_58_ = lean_ctor_get(v_fst_55_, 1);
v_isSharedCheck_66_ = !lean_is_exclusive(v_fst_55_);
if (v_isSharedCheck_66_ == 0)
{
v___x_60_ = v_fst_55_;
v_isShared_61_ = v_isSharedCheck_66_;
goto v_resetjp_59_;
}
else
{
lean_inc(v_snd_58_);
lean_inc(v_fst_57_);
lean_dec(v_fst_55_);
v___x_60_ = lean_box(0);
v_isShared_61_ = v_isSharedCheck_66_;
goto v_resetjp_59_;
}
v_resetjp_59_:
{
lean_object* v___f_62_; lean_object* v___x_64_; 
v___f_62_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_resG___redArg___lam__0___boxed), 6, 3);
lean_closure_set(v___f_62_, 0, v_snd_58_);
lean_closure_set(v___f_62_, 1, v_J_53_);
lean_closure_set(v___f_62_, 2, v_snd_56_);
if (v_isShared_61_ == 0)
{
lean_ctor_set(v___x_60_, 1, v___f_62_);
v___x_64_ = v___x_60_;
goto v_reusejp_63_;
}
else
{
lean_object* v_reuseFailAlloc_65_; 
v_reuseFailAlloc_65_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_65_, 0, v_fst_57_);
lean_ctor_set(v_reuseFailAlloc_65_, 1, v___f_62_);
v___x_64_ = v_reuseFailAlloc_65_;
goto v_reusejp_63_;
}
v_reusejp_63_:
{
return v___x_64_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG(lean_object* v_k_67_, lean_object* v_d_68_, lean_object* v_n_69_, lean_object* v_J_70_, lean_object* v_p_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Soundness_resG___redArg(v_J_70_, v_p_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_resG___boxed(lean_object* v_k_73_, lean_object* v_d_74_, lean_object* v_n_75_, lean_object* v_J_76_, lean_object* v_p_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_Soundness_resG(v_k_73_, v_d_74_, v_n_75_, v_J_76_, v_p_77_);
lean_dec(v_n_75_);
lean_dec(v_d_74_);
lean_dec(v_k_73_);
return v_res_78_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Constructions_Pi(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GaussLayerK(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_RunExact(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_LawMix(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Constructions_Pi(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GaussLayerK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_RunExact(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
