// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Align
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Prod public import TensorEngine.Proofs.Programs.Adam.Defs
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg___lam__0(lean_object* v_z_1_, lean_object* v_L_2_, lean_object* v_R_3_, lean_object* v_p_4_){
_start:
{
lean_object* v_fst_5_; lean_object* v_snd_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
v_fst_5_ = lean_ctor_get(v_z_1_, 0);
lean_inc(v_fst_5_);
v_snd_6_ = lean_ctor_get(v_z_1_, 1);
lean_inc(v_snd_6_);
lean_dec_ref(v_z_1_);
lean_inc(v_p_4_);
v___x_7_ = lean_apply_2(v_L_2_, v_fst_5_, v_p_4_);
v___x_8_ = lean_apply_2(v_R_3_, v_snd_6_, v_p_4_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_7_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg(lean_object* v_P_10_, lean_object* v_L_11_, lean_object* v_R_12_, lean_object* v_z_13_){
_start:
{
lean_object* v___f_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v___f_14_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg___lam__0), 4, 3);
lean_closure_set(v___f_14_, 0, v_z_13_);
lean_closure_set(v___f_14_, 1, v_L_11_);
lean_closure_set(v___f_14_, 2, v_R_12_);
v___x_15_ = l_List_finRange(v_P_10_);
v___x_16_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_15_, v___f_14_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing(lean_object* v_00_u03b1_17_, lean_object* v_00_u03b2_18_, lean_object* v_P_19_, lean_object* v_L_20_, lean_object* v_R_21_, lean_object* v_z_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_pairing___redArg(v_P_19_, v_L_20_, v_R_21_, v_z_22_);
return v___x_23_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Prod(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Align(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Prod(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
