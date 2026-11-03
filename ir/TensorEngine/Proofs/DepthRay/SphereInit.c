// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.SphereInit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.ActLower.Gaussian public import TensorEngine.Proofs.DepthRay.Sphere public import TensorEngine.Proofs.DepthRay.Suffix public import TensorEngine.Proofs.Programs.Stability.OpNorm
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___redArg(lean_object* v_L_1_, lean_object* v_00_u03c9_2_, lean_object* v_l_3_, lean_object* v_a_4_, lean_object* v_a_5_){
_start:
{
uint8_t v___x_6_; 
v___x_6_ = lean_nat_dec_lt(v_l_3_, v_L_1_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_a_5_);
lean_dec(v_a_4_);
lean_dec(v_l_3_);
lean_dec_ref(v_00_u03c9_2_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v___x_8_; lean_object* v_fst_9_; lean_object* v___x_10_; 
v___x_8_ = lean_apply_1(v_00_u03c9_2_, v_l_3_);
v_fst_9_ = lean_ctor_get(v___x_8_, 0);
lean_inc(v_fst_9_);
lean_dec_ref(v___x_8_);
v___x_10_ = lean_apply_2(v_fst_9_, v_a_4_, v_a_5_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___redArg___boxed(lean_object* v_L_11_, lean_object* v_00_u03c9_12_, lean_object* v_l_13_, lean_object* v_a_14_, lean_object* v_a_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_DepthRay_wa___redArg(v_L_11_, v_00_u03c9_12_, v_l_13_, v_a_14_, v_a_15_);
lean_dec(v_L_11_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa(lean_object* v_m_17_, lean_object* v_n_18_, lean_object* v_L_19_, lean_object* v_00_u03c9_20_, lean_object* v_l_21_, lean_object* v_a_22_, lean_object* v_a_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_DepthRay_wa___redArg(v_L_19_, v_00_u03c9_20_, v_l_21_, v_a_22_, v_a_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wa___boxed(lean_object* v_m_25_, lean_object* v_n_26_, lean_object* v_L_27_, lean_object* v_00_u03c9_28_, lean_object* v_l_29_, lean_object* v_a_30_, lean_object* v_a_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_DepthRay_wa(v_m_25_, v_n_26_, v_L_27_, v_00_u03c9_28_, v_l_29_, v_a_30_, v_a_31_);
lean_dec(v_L_27_);
lean_dec(v_n_26_);
lean_dec(v_m_25_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___redArg(lean_object* v_L_33_, lean_object* v_00_u03c9_34_, lean_object* v_l_35_, lean_object* v_a_36_, lean_object* v_a_37_){
_start:
{
uint8_t v___x_38_; 
v___x_38_ = lean_nat_dec_lt(v_l_35_, v_L_33_);
if (v___x_38_ == 0)
{
lean_object* v___x_39_; 
lean_dec(v_a_37_);
lean_dec(v_a_36_);
lean_dec(v_l_35_);
lean_dec_ref(v_00_u03c9_34_);
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_39_;
}
else
{
lean_object* v___x_40_; lean_object* v_snd_41_; lean_object* v___x_42_; 
v___x_40_ = lean_apply_1(v_00_u03c9_34_, v_l_35_);
v_snd_41_ = lean_ctor_get(v___x_40_, 1);
lean_inc(v_snd_41_);
lean_dec_ref(v___x_40_);
v___x_42_ = lean_apply_2(v_snd_41_, v_a_36_, v_a_37_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___redArg___boxed(lean_object* v_L_43_, lean_object* v_00_u03c9_44_, lean_object* v_l_45_, lean_object* v_a_46_, lean_object* v_a_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_DepthRay_wb___redArg(v_L_43_, v_00_u03c9_44_, v_l_45_, v_a_46_, v_a_47_);
lean_dec(v_L_43_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb(lean_object* v_m_49_, lean_object* v_n_50_, lean_object* v_L_51_, lean_object* v_00_u03c9_52_, lean_object* v_l_53_, lean_object* v_a_54_, lean_object* v_a_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_TensorEngine_TensorEngine_DepthRay_wb___redArg(v_L_51_, v_00_u03c9_52_, v_l_53_, v_a_54_, v_a_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wb___boxed(lean_object* v_m_57_, lean_object* v_n_58_, lean_object* v_L_59_, lean_object* v_00_u03c9_60_, lean_object* v_l_61_, lean_object* v_a_62_, lean_object* v_a_63_){
_start:
{
lean_object* v_res_64_; 
v_res_64_ = lp_TensorEngine_TensorEngine_DepthRay_wb(v_m_57_, v_n_58_, v_L_59_, v_00_u03c9_60_, v_l_61_, v_a_62_, v_a_63_);
lean_dec(v_L_59_);
lean_dec(v_n_58_);
lean_dec(v_m_57_);
return v_res_64_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Sphere(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Suffix(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_SphereInit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Sphere(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Suffix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
