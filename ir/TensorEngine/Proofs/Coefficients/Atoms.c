// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.Atoms
// Imports: public import Init public meta import Init public import Mathlib.Probability.CDF public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Proofs.ActLower.Brackets public import TensorEngine.Proofs.Coefficients.Check public import TensorEngine.Proofs.Gelu.CdfSeries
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_extend(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_extend___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_atomOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_atomOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_Atom_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_Atom_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_extend(lean_object* v_k_1_, lean_object* v_00_u03b8_2_, lean_object* v_i_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_i_3_, v_k_1_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; 
lean_dec(v_i_3_);
lean_dec(v_00_u03b8_2_);
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_5_;
}
else
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_00_u03b8_2_, v_i_3_);
return v___x_6_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_extend___boxed(lean_object* v_k_7_, lean_object* v_00_u03b8_8_, lean_object* v_i_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Coefficients_extend(v_k_7_, v_00_u03b8_8_, v_i_9_);
lean_dec(v_k_7_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_atomOk_match__1_splitter___redArg(lean_object* v_x_11_, lean_object* v_x_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_, lean_object* v_h__3_16_, lean_object* v_h__4_17_){
_start:
{
switch(lean_obj_tag(v_x_11_))
{
case 0:
{
lean_object* v___x_18_; 
lean_dec(v_h__4_17_);
lean_dec(v_h__3_16_);
lean_dec(v_h__2_15_);
v___x_18_ = lean_apply_2(v_h__1_14_, v_x_12_, v_x_13_);
return v___x_18_;
}
case 1:
{
uint8_t v_m_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
lean_dec(v_h__4_17_);
lean_dec(v_h__3_16_);
lean_dec(v_h__1_14_);
v_m_19_ = lean_ctor_get_uint8(v_x_11_, 0);
lean_dec_ref_known(v_x_11_, 0);
v___x_20_ = lean_box(v_m_19_);
v___x_21_ = lean_apply_3(v_h__2_15_, v___x_20_, v_x_12_, v_x_13_);
return v___x_21_;
}
case 2:
{
lean_object* v_m_22_; lean_object* v___x_23_; 
lean_dec(v_h__4_17_);
lean_dec(v_h__2_15_);
lean_dec(v_h__1_14_);
v_m_22_ = lean_ctor_get(v_x_11_, 0);
lean_inc(v_m_22_);
lean_dec_ref_known(v_x_11_, 1);
v___x_23_ = lean_apply_3(v_h__3_16_, v_m_22_, v_x_12_, v_x_13_);
return v___x_23_;
}
default: 
{
lean_object* v___x_24_; 
lean_dec(v_h__3_16_);
lean_dec(v_h__2_15_);
lean_dec(v_h__1_14_);
v___x_24_ = lean_apply_2(v_h__4_17_, v_x_12_, v_x_13_);
return v___x_24_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_atomOk_match__1_splitter(lean_object* v_motive_25_, lean_object* v_x_26_, lean_object* v_x_27_, lean_object* v_x_28_, lean_object* v_h__1_29_, lean_object* v_h__2_30_, lean_object* v_h__3_31_, lean_object* v_h__4_32_){
_start:
{
switch(lean_obj_tag(v_x_26_))
{
case 0:
{
lean_object* v___x_33_; 
lean_dec(v_h__4_32_);
lean_dec(v_h__3_31_);
lean_dec(v_h__2_30_);
v___x_33_ = lean_apply_2(v_h__1_29_, v_x_27_, v_x_28_);
return v___x_33_;
}
case 1:
{
uint8_t v_m_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_h__4_32_);
lean_dec(v_h__3_31_);
lean_dec(v_h__1_29_);
v_m_34_ = lean_ctor_get_uint8(v_x_26_, 0);
lean_dec_ref_known(v_x_26_, 0);
v___x_35_ = lean_box(v_m_34_);
v___x_36_ = lean_apply_3(v_h__2_30_, v___x_35_, v_x_27_, v_x_28_);
return v___x_36_;
}
case 2:
{
lean_object* v_m_37_; lean_object* v___x_38_; 
lean_dec(v_h__4_32_);
lean_dec(v_h__2_30_);
lean_dec(v_h__1_29_);
v_m_37_ = lean_ctor_get(v_x_26_, 0);
lean_inc(v_m_37_);
lean_dec_ref_known(v_x_26_, 1);
v___x_38_ = lean_apply_3(v_h__3_31_, v_m_37_, v_x_27_, v_x_28_);
return v___x_38_;
}
default: 
{
lean_object* v___x_39_; 
lean_dec(v_h__3_31_);
lean_dec(v_h__2_30_);
lean_dec(v_h__1_29_);
v___x_39_ = lean_apply_2(v_h__4_32_, v_x_27_, v_x_28_);
return v___x_39_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_Atom_eval_match__1_splitter___redArg(lean_object* v_x_40_, lean_object* v_h__1_41_, lean_object* v_h__2_42_, lean_object* v_h__3_43_, lean_object* v_h__4_44_){
_start:
{
switch(lean_obj_tag(v_x_40_))
{
case 0:
{
lean_object* v___x_45_; lean_object* v___x_46_; 
lean_dec(v_h__4_44_);
lean_dec(v_h__3_43_);
lean_dec(v_h__2_42_);
v___x_45_ = lean_box(0);
v___x_46_ = lean_apply_1(v_h__1_41_, v___x_45_);
return v___x_46_;
}
case 1:
{
uint8_t v_m_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_h__4_44_);
lean_dec(v_h__3_43_);
lean_dec(v_h__1_41_);
v_m_47_ = lean_ctor_get_uint8(v_x_40_, 0);
lean_dec_ref_known(v_x_40_, 0);
v___x_48_ = lean_box(v_m_47_);
v___x_49_ = lean_apply_1(v_h__2_42_, v___x_48_);
return v___x_49_;
}
case 2:
{
lean_object* v_m_50_; lean_object* v___x_51_; 
lean_dec(v_h__4_44_);
lean_dec(v_h__2_42_);
lean_dec(v_h__1_41_);
v_m_50_ = lean_ctor_get(v_x_40_, 0);
lean_inc(v_m_50_);
lean_dec_ref_known(v_x_40_, 1);
v___x_51_ = lean_apply_1(v_h__3_43_, v_m_50_);
return v___x_51_;
}
default: 
{
lean_object* v___x_52_; lean_object* v___x_53_; 
lean_dec(v_h__3_43_);
lean_dec(v_h__2_42_);
lean_dec(v_h__1_41_);
v___x_52_ = lean_box(0);
v___x_53_ = lean_apply_1(v_h__4_44_, v___x_52_);
return v___x_53_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_Atoms_0__TensorEngine_Coefficients_Atom_eval_match__1_splitter(lean_object* v_motive_54_, lean_object* v_x_55_, lean_object* v_h__1_56_, lean_object* v_h__2_57_, lean_object* v_h__3_58_, lean_object* v_h__4_59_){
_start:
{
switch(lean_obj_tag(v_x_55_))
{
case 0:
{
lean_object* v___x_60_; lean_object* v___x_61_; 
lean_dec(v_h__4_59_);
lean_dec(v_h__3_58_);
lean_dec(v_h__2_57_);
v___x_60_ = lean_box(0);
v___x_61_ = lean_apply_1(v_h__1_56_, v___x_60_);
return v___x_61_;
}
case 1:
{
uint8_t v_m_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
lean_dec(v_h__4_59_);
lean_dec(v_h__3_58_);
lean_dec(v_h__1_56_);
v_m_62_ = lean_ctor_get_uint8(v_x_55_, 0);
lean_dec_ref_known(v_x_55_, 0);
v___x_63_ = lean_box(v_m_62_);
v___x_64_ = lean_apply_1(v_h__2_57_, v___x_63_);
return v___x_64_;
}
case 2:
{
lean_object* v_m_65_; lean_object* v___x_66_; 
lean_dec(v_h__4_59_);
lean_dec(v_h__2_57_);
lean_dec(v_h__1_56_);
v_m_65_ = lean_ctor_get(v_x_55_, 0);
lean_inc(v_m_65_);
lean_dec_ref_known(v_x_55_, 1);
v___x_66_ = lean_apply_1(v_h__3_58_, v_m_65_);
return v___x_66_;
}
default: 
{
lean_object* v___x_67_; lean_object* v___x_68_; 
lean_dec(v_h__3_58_);
lean_dec(v_h__2_57_);
lean_dec(v_h__1_56_);
v___x_67_ = lean_box(0);
v___x_68_ = lean_apply_1(v_h__4_59_, v___x_67_);
return v___x_68_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_CDF(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Brackets(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Gelu_CdfSeries(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Atoms(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_CDF(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_Brackets(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Gelu_CdfSeries(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
