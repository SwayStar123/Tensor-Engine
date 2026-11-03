// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.Meas
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.TrainedDeep.Net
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
lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
lean_object* v_zero_5_; uint8_t v_isZero_6_; 
v_zero_5_ = lean_unsigned_to_nat(0u);
v_isZero_6_ = lean_nat_dec_eq(v_x_1_, v_zero_5_);
if (v_isZero_6_ == 1)
{
lean_object* v___x_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v___x_7_ = lean_box(0);
v___x_8_ = lean_apply_1(v_h__1_2_, v___x_7_);
return v___x_8_;
}
else
{
lean_object* v_one_9_; lean_object* v_n_10_; uint8_t v_isZero_11_; 
lean_dec(v_h__1_2_);
v_one_9_ = lean_unsigned_to_nat(1u);
v_n_10_ = lean_nat_sub(v_x_1_, v_one_9_);
v_isZero_11_ = lean_nat_dec_eq(v_n_10_, v_zero_5_);
if (v_isZero_11_ == 1)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_n_10_);
lean_dec(v_h__3_4_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_3_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_n_14_; uint8_t v_isZero_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
lean_dec(v_h__2_3_);
v_n_14_ = lean_nat_sub(v_n_10_, v_one_9_);
lean_dec(v_n_10_);
v_isZero_15_ = lean_nat_dec_eq(v_n_14_, v_zero_5_);
lean_dec(v_n_14_);
v___x_16_ = lean_box(0);
v___x_17_ = lean_apply_1(v_h__3_4_, v___x_16_);
return v___x_17_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___redArg___boxed(lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_, lean_object* v_h__3_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___redArg(v_x_18_, v_h__1_19_, v_h__2_20_, v_h__3_21_);
lean_dec(v_x_18_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter(lean_object* v_motive_23_, lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_, lean_object* v_h__3_27_){
_start:
{
lean_object* v_zero_28_; uint8_t v_isZero_29_; 
v_zero_28_ = lean_unsigned_to_nat(0u);
v_isZero_29_ = lean_nat_dec_eq(v_x_24_, v_zero_28_);
if (v_isZero_29_ == 1)
{
lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_h__3_27_);
lean_dec(v_h__2_26_);
v___x_30_ = lean_box(0);
v___x_31_ = lean_apply_1(v_h__1_25_, v___x_30_);
return v___x_31_;
}
else
{
lean_object* v_one_32_; lean_object* v_n_33_; uint8_t v_isZero_34_; 
lean_dec(v_h__1_25_);
v_one_32_ = lean_unsigned_to_nat(1u);
v_n_33_ = lean_nat_sub(v_x_24_, v_one_32_);
v_isZero_34_ = lean_nat_dec_eq(v_n_33_, v_zero_28_);
if (v_isZero_34_ == 1)
{
lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_n_33_);
lean_dec(v_h__3_27_);
v___x_35_ = lean_box(0);
v___x_36_ = lean_apply_1(v_h__2_26_, v___x_35_);
return v___x_36_;
}
else
{
lean_object* v_n_37_; uint8_t v_isZero_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__2_26_);
v_n_37_ = lean_nat_sub(v_n_33_, v_one_32_);
lean_dec(v_n_33_);
v_isZero_38_ = lean_nat_dec_eq(v_n_37_, v_zero_28_);
lean_dec(v_n_37_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__3_27_, v___x_39_);
return v___x_40_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter___boxed(lean_object* v_motive_41_, lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_, lean_object* v_h__3_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedDeep_Meas_0__TensorEngine_Rules_TrainedDeep_linChg_match__1_splitter(v_motive_41_, v_x_42_, v_h__1_43_, v_h__2_44_, v_h__3_45_);
lean_dec(v_x_42_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats___redArg(lean_object* v_n_47_, lean_object* v_m_48_, lean_object* v_M_49_, lean_object* v_l_50_, lean_object* v_N_51_, lean_object* v_00_u03c9_52_){
_start:
{
lean_object* v_Wa_53_; lean_object* v_Wb_54_; lean_object* v___x_55_; lean_object* v_G_56_; lean_object* v_00_u0394W_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v_G_61_; lean_object* v_00_u0394W_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; 
v_Wa_53_ = lean_ctor_get(v_M_49_, 2);
lean_inc_ref(v_Wa_53_);
v_Wb_54_ = lean_ctor_get(v_M_49_, 3);
lean_inc_ref(v_Wb_54_);
lean_dec_ref(v_M_49_);
lean_inc(v_l_50_);
v___x_55_ = lean_apply_1(v_Wa_53_, v_l_50_);
v_G_56_ = lean_ctor_get(v___x_55_, 3);
lean_inc(v_G_56_);
v_00_u0394W_57_ = lean_ctor_get(v___x_55_, 4);
lean_inc(v_00_u0394W_57_);
lean_inc_n(v_00_u03c9_52_, 5);
lean_inc_n(v_N_51_, 5);
lean_inc_ref(v_n_47_);
lean_inc_ref(v_m_48_);
v___x_58_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___boxed), 8, 6);
lean_closure_set(v___x_58_, 0, lean_box(0));
lean_closure_set(v___x_58_, 1, v_m_48_);
lean_closure_set(v___x_58_, 2, v_n_47_);
lean_closure_set(v___x_58_, 3, v___x_55_);
lean_closure_set(v___x_58_, 4, v_N_51_);
lean_closure_set(v___x_58_, 5, v_00_u03c9_52_);
v___x_59_ = lean_apply_2(v_G_56_, v_N_51_, v_00_u03c9_52_);
v___x_60_ = lean_apply_1(v_Wb_54_, v_l_50_);
v_G_61_ = lean_ctor_get(v___x_60_, 3);
lean_inc(v_G_61_);
v_00_u0394W_62_ = lean_ctor_get(v___x_60_, 4);
lean_inc(v_00_u0394W_62_);
v___x_63_ = lean_apply_2(v_00_u0394W_57_, v_N_51_, v_00_u03c9_52_);
v___x_64_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_64_, 0, v___x_59_);
lean_ctor_set(v___x_64_, 1, v___x_63_);
v___x_65_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_65_, 0, v___x_58_);
lean_ctor_set(v___x_65_, 1, v___x_64_);
v___x_66_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___boxed), 8, 6);
lean_closure_set(v___x_66_, 0, lean_box(0));
lean_closure_set(v___x_66_, 1, v_n_47_);
lean_closure_set(v___x_66_, 2, v_m_48_);
lean_closure_set(v___x_66_, 3, v___x_60_);
lean_closure_set(v___x_66_, 4, v_N_51_);
lean_closure_set(v___x_66_, 5, v_00_u03c9_52_);
v___x_67_ = lean_apply_2(v_G_61_, v_N_51_, v_00_u03c9_52_);
v___x_68_ = lean_apply_2(v_00_u0394W_62_, v_N_51_, v_00_u03c9_52_);
v___x_69_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_67_);
lean_ctor_set(v___x_69_, 1, v___x_68_);
v___x_70_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_70_, 0, v___x_66_);
lean_ctor_set(v___x_70_, 1, v___x_69_);
v___x_71_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_71_, 0, v___x_65_);
lean_ctor_set(v___x_71_, 1, v___x_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats(lean_object* v_00_u03a9_72_, lean_object* v_d0_73_, lean_object* v_n_74_, lean_object* v_m_75_, lean_object* v_d3_76_, lean_object* v_M_77_, lean_object* v_l_78_, lean_object* v_N_79_, lean_object* v_00_u03c9_80_){
_start:
{
lean_object* v___x_81_; 
v___x_81_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats___redArg(v_n_74_, v_m_75_, v_M_77_, v_l_78_, v_N_79_, v_00_u03c9_80_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats___boxed(lean_object* v_00_u03a9_82_, lean_object* v_d0_83_, lean_object* v_n_84_, lean_object* v_m_85_, lean_object* v_d3_86_, lean_object* v_M_87_, lean_object* v_l_88_, lean_object* v_N_89_, lean_object* v_00_u03c9_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_mats(v_00_u03a9_82_, v_d0_83_, v_n_84_, v_m_85_, v_d3_86_, v_M_87_, v_l_88_, v_N_89_, v_00_u03c9_90_);
lean_dec_ref(v_d3_86_);
lean_dec_ref(v_d0_83_);
return v_res_91_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Net(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Meas(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
