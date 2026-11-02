// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.HalfSym
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import TensorEngine.Proofs.TrainedStack.HalfStack public import TensorEngine.Proofs.TrainedDeep.Sym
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg___lam__0(lean_object* v_o_1_, lean_object* v_a_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___f_5_; 
v___x_4_ = lean_apply_2(v_o_1_, v_a_2_, v_b_3_);
v___f_5_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_5_, 0, v___x_4_);
return v___f_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg(lean_object* v_00_u03b8_6_){
_start:
{
lean_object* v_g_7_; lean_object* v_q_8_; lean_object* v_k_9_; lean_object* v_v_10_; lean_object* v_o_11_; lean_object* v_fq_12_; lean_object* v_fk_13_; lean_object* v___x_15_; uint8_t v_isShared_16_; uint8_t v_isSharedCheck_21_; 
v_g_7_ = lean_ctor_get(v_00_u03b8_6_, 0);
v_q_8_ = lean_ctor_get(v_00_u03b8_6_, 1);
v_k_9_ = lean_ctor_get(v_00_u03b8_6_, 2);
v_v_10_ = lean_ctor_get(v_00_u03b8_6_, 3);
v_o_11_ = lean_ctor_get(v_00_u03b8_6_, 4);
v_fq_12_ = lean_ctor_get(v_00_u03b8_6_, 5);
v_fk_13_ = lean_ctor_get(v_00_u03b8_6_, 6);
v_isSharedCheck_21_ = !lean_is_exclusive(v_00_u03b8_6_);
if (v_isSharedCheck_21_ == 0)
{
v___x_15_ = v_00_u03b8_6_;
v_isShared_16_ = v_isSharedCheck_21_;
goto v_resetjp_14_;
}
else
{
lean_inc(v_fk_13_);
lean_inc(v_fq_12_);
lean_inc(v_o_11_);
lean_inc(v_v_10_);
lean_inc(v_k_9_);
lean_inc(v_q_8_);
lean_inc(v_g_7_);
lean_dec(v_00_u03b8_6_);
v___x_15_ = lean_box(0);
v_isShared_16_ = v_isSharedCheck_21_;
goto v_resetjp_14_;
}
v_resetjp_14_:
{
lean_object* v___f_17_; lean_object* v___x_19_; 
v___f_17_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg___lam__0), 3, 1);
lean_closure_set(v___f_17_, 0, v_o_11_);
if (v_isShared_16_ == 0)
{
lean_ctor_set(v___x_15_, 4, v___f_17_);
v___x_19_ = v___x_15_;
goto v_reusejp_18_;
}
else
{
lean_object* v_reuseFailAlloc_20_; 
v_reuseFailAlloc_20_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_20_, 0, v_g_7_);
lean_ctor_set(v_reuseFailAlloc_20_, 1, v_q_8_);
lean_ctor_set(v_reuseFailAlloc_20_, 2, v_k_9_);
lean_ctor_set(v_reuseFailAlloc_20_, 3, v_v_10_);
lean_ctor_set(v_reuseFailAlloc_20_, 4, v___f_17_);
lean_ctor_set(v_reuseFailAlloc_20_, 5, v_fq_12_);
lean_ctor_set(v_reuseFailAlloc_20_, 6, v_fk_13_);
v___x_19_ = v_reuseFailAlloc_20_;
goto v_reusejp_18_;
}
v_reusejp_18_:
{
return v___x_19_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO(lean_object* v_n_22_, lean_object* v_00_u03b8_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___redArg(v_00_u03b8_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO___boxed(lean_object* v_n_25_, lean_object* v_00_u03b8_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipO(v_n_25_, v_00_u03b8_26_);
lean_dec(v_n_25_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg___lam__0(lean_object* v_b_28_, lean_object* v_a_29_, lean_object* v_r_30_){
_start:
{
lean_object* v___x_31_; lean_object* v___f_32_; 
v___x_31_ = lean_apply_2(v_b_28_, v_a_29_, v_r_30_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_32_, 0, v___x_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg(lean_object* v_00_u03b8_33_){
_start:
{
lean_object* v_g_34_; lean_object* v_a_35_; lean_object* v_b_36_; lean_object* v___x_38_; uint8_t v_isShared_39_; uint8_t v_isSharedCheck_44_; 
v_g_34_ = lean_ctor_get(v_00_u03b8_33_, 0);
v_a_35_ = lean_ctor_get(v_00_u03b8_33_, 1);
v_b_36_ = lean_ctor_get(v_00_u03b8_33_, 2);
v_isSharedCheck_44_ = !lean_is_exclusive(v_00_u03b8_33_);
if (v_isSharedCheck_44_ == 0)
{
v___x_38_ = v_00_u03b8_33_;
v_isShared_39_ = v_isSharedCheck_44_;
goto v_resetjp_37_;
}
else
{
lean_inc(v_b_36_);
lean_inc(v_a_35_);
lean_inc(v_g_34_);
lean_dec(v_00_u03b8_33_);
v___x_38_ = lean_box(0);
v_isShared_39_ = v_isSharedCheck_44_;
goto v_resetjp_37_;
}
v_resetjp_37_:
{
lean_object* v___f_40_; lean_object* v___x_42_; 
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg___lam__0), 3, 1);
lean_closure_set(v___f_40_, 0, v_b_36_);
if (v_isShared_39_ == 0)
{
lean_ctor_set(v___x_38_, 2, v___f_40_);
v___x_42_ = v___x_38_;
goto v_reusejp_41_;
}
else
{
lean_object* v_reuseFailAlloc_43_; 
v_reuseFailAlloc_43_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v_reuseFailAlloc_43_, 0, v_g_34_);
lean_ctor_set(v_reuseFailAlloc_43_, 1, v_a_35_);
lean_ctor_set(v_reuseFailAlloc_43_, 2, v___f_40_);
v___x_42_ = v_reuseFailAlloc_43_;
goto v_reusejp_41_;
}
v_reusejp_41_:
{
return v___x_42_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB(lean_object* v_n_45_, lean_object* v_m_46_, lean_object* v_00_u03b8_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___redArg(v_00_u03b8_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB___boxed(lean_object* v_n_49_, lean_object* v_m_50_, lean_object* v_00_u03b8_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_flipB(v_n_49_, v_m_50_, v_00_u03b8_51_);
lean_dec(v_m_50_);
lean_dec(v_n_49_);
return v_res_52_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_HalfStack(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Sym(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_HalfSym(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_HalfStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Sym(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
