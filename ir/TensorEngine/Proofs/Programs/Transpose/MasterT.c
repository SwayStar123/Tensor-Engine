// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Transpose.MasterT
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Kernel public import TensorEngine.Proofs.Programs.Transpose.LocPL public import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___redArg(lean_object* v_k_1_, lean_object* v_E_2_, lean_object* v_i_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_E_2_, v_i_3_, v_k_1_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol(lean_object* v_n_5_, lean_object* v_k_6_, lean_object* v_E_7_, lean_object* v_i_8_){
_start:
{
lean_object* v___x_9_; 
v___x_9_ = lean_apply_2(v_E_7_, v_i_8_, v_k_6_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___boxed(lean_object* v_n_10_, lean_object* v_k_11_, lean_object* v_E_12_, lean_object* v_i_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_lastCol(v_n_10_, v_k_11_, v_E_12_, v_i_13_);
lean_dec(v_n_10_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object* v_x_15_, lean_object* v_h__1_16_, lean_object* v_h__2_17_){
_start:
{
lean_object* v_zero_18_; uint8_t v_isZero_19_; 
v_zero_18_ = lean_unsigned_to_nat(0u);
v_isZero_19_ = lean_nat_dec_eq(v_x_15_, v_zero_18_);
if (v_isZero_19_ == 1)
{
lean_object* v___x_20_; lean_object* v___x_21_; 
lean_dec(v_h__2_17_);
v___x_20_ = lean_box(0);
v___x_21_ = lean_apply_1(v_h__1_16_, v___x_20_);
return v___x_21_;
}
else
{
lean_object* v_one_22_; lean_object* v_n_23_; lean_object* v___x_24_; 
lean_dec(v_h__1_16_);
v_one_22_ = lean_unsigned_to_nat(1u);
v_n_23_ = lean_nat_sub(v_x_15_, v_one_22_);
v___x_24_ = lean_apply_1(v_h__2_17_, v_n_23_);
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(v_x_25_, v_h__1_26_, v_h__2_27_);
lean_dec(v_x_25_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object* v_motive_29_, lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
lean_object* v_zero_33_; uint8_t v_isZero_34_; 
v_zero_33_ = lean_unsigned_to_nat(0u);
v_isZero_34_ = lean_nat_dec_eq(v_x_30_, v_zero_33_);
if (v_isZero_34_ == 1)
{
lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_h__2_32_);
v___x_35_ = lean_box(0);
v___x_36_ = lean_apply_1(v_h__1_31_, v___x_35_);
return v___x_36_;
}
else
{
lean_object* v_one_37_; lean_object* v_n_38_; lean_object* v___x_39_; 
lean_dec(v_h__1_31_);
v_one_37_ = lean_unsigned_to_nat(1u);
v_n_38_ = lean_nat_sub(v_x_30_, v_one_37_);
v___x_39_ = lean_apply_1(v_h__2_32_, v_n_38_);
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object* v_motive_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_gvarsT_match__1_splitter(v_motive_40_, v_x_41_, v_h__1_42_, v_h__2_43_);
lean_dec(v_x_41_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___redArg(lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
lean_object* v_zero_48_; uint8_t v_isZero_49_; 
v_zero_48_ = lean_unsigned_to_nat(0u);
v_isZero_49_ = lean_nat_dec_eq(v_x_45_, v_zero_48_);
if (v_isZero_49_ == 1)
{
lean_object* v___x_50_; lean_object* v___x_51_; 
lean_dec(v_h__2_47_);
v___x_50_ = lean_box(0);
v___x_51_ = lean_apply_1(v_h__1_46_, v___x_50_);
return v___x_51_;
}
else
{
lean_object* v_one_52_; lean_object* v_n_53_; lean_object* v___x_54_; 
lean_dec(v_h__1_46_);
v_one_52_ = lean_unsigned_to_nat(1u);
v_n_53_ = lean_nat_sub(v_x_45_, v_one_52_);
v___x_54_ = lean_apply_1(v_h__2_47_, v_n_53_);
return v___x_54_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___redArg___boxed(lean_object* v_x_55_, lean_object* v_h__1_56_, lean_object* v_h__2_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___redArg(v_x_55_, v_h__1_56_, v_h__2_57_);
lean_dec(v_x_55_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter(lean_object* v_motive_59_, lean_object* v_x_60_, lean_object* v_h__1_61_, lean_object* v_h__2_62_){
_start:
{
lean_object* v_zero_63_; uint8_t v_isZero_64_; 
v_zero_63_ = lean_unsigned_to_nat(0u);
v_isZero_64_ = lean_nat_dec_eq(v_x_60_, v_zero_63_);
if (v_isZero_64_ == 1)
{
lean_object* v___x_65_; lean_object* v___x_66_; 
lean_dec(v_h__2_62_);
v___x_65_ = lean_box(0);
v___x_66_ = lean_apply_1(v_h__1_61_, v___x_65_);
return v___x_66_;
}
else
{
lean_object* v_one_67_; lean_object* v_n_68_; lean_object* v___x_69_; 
lean_dec(v_h__1_61_);
v_one_67_ = lean_unsigned_to_nat(1u);
v_n_68_ = lean_nat_sub(v_x_60_, v_one_67_);
v___x_69_ = lean_apply_1(v_h__2_62_, v_n_68_);
return v___x_69_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter___boxed(lean_object* v_motive_70_, lean_object* v_x_71_, lean_object* v_h__1_72_, lean_object* v_h__2_73_){
_start:
{
lean_object* v_res_74_; 
v_res_74_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Transpose_MasterT_0__TensorEngine_Programs_thetaHat_match__1_splitter(v_motive_70_, v_x_71_, v_h__1_72_, v_h__2_73_);
lean_dec(v_x_71_);
return v_res_74_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Kernel(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_LocPL(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleTLaw(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_MasterT(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Kernel(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_LocPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleTLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
