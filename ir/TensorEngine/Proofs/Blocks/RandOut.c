// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RandOut
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.RandGen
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
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___redArg(lean_object* v_S_1_, lean_object* v_d_2_, lean_object* v_r_3_, lean_object* v_p_4_, lean_object* v_b_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_6_ = lean_unsigned_to_nat(3u);
v___x_7_ = lean_nat_mul(v___x_6_, v_S_1_);
v___x_8_ = lean_nat_add(v_d_2_, v___x_7_);
lean_dec(v___x_7_);
v___x_9_ = lean_nat_add(v___x_8_, v_p_4_);
lean_dec(v___x_8_);
v___x_10_ = lean_apply_2(v_r_3_, v___x_9_, v_b_5_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___redArg___boxed(lean_object* v_S_11_, lean_object* v_d_12_, lean_object* v_r_13_, lean_object* v_p_14_, lean_object* v_b_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Blocks_outRows___redArg(v_S_11_, v_d_12_, v_r_13_, v_p_14_, v_b_15_);
lean_dec(v_p_14_);
lean_dec(v_d_12_);
lean_dec(v_S_11_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows(lean_object* v_S_17_, lean_object* v_d_18_, lean_object* v_dh_19_, lean_object* v_r_20_, lean_object* v_p_21_, lean_object* v_b_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Blocks_outRows___redArg(v_S_17_, v_d_18_, v_r_20_, v_p_21_, v_b_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outRows___boxed(lean_object* v_S_24_, lean_object* v_d_25_, lean_object* v_dh_26_, lean_object* v_r_27_, lean_object* v_p_28_, lean_object* v_b_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Blocks_outRows(v_S_24_, v_d_25_, v_dh_26_, v_r_27_, v_p_28_, v_b_29_);
lean_dec(v_p_28_);
lean_dec(v_dh_26_);
lean_dec(v_d_25_);
lean_dec(v_S_24_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___redArg(lean_object* v_d_31_, lean_object* v_W_32_, lean_object* v_a_33_){
_start:
{
lean_object* v_fst_34_; lean_object* v___x_35_; lean_object* v___x_36_; uint8_t v___x_37_; 
v_fst_34_ = lean_ctor_get(v_a_33_, 0);
v___x_35_ = lean_unsigned_to_nat(3u);
v___x_36_ = lean_nat_add(v_d_31_, v___x_35_);
v___x_37_ = lean_nat_dec_eq(v_fst_34_, v___x_36_);
lean_dec(v___x_36_);
if (v___x_37_ == 0)
{
lean_object* v___x_38_; 
v___x_38_ = lean_apply_1(v_W_32_, v_a_33_);
return v___x_38_;
}
else
{
lean_object* v___x_39_; 
lean_dec_ref(v_a_33_);
lean_dec(v_W_32_);
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___redArg___boxed(lean_object* v_d_40_, lean_object* v_W_41_, lean_object* v_a_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Blocks_maskO___redArg(v_d_40_, v_W_41_, v_a_42_);
lean_dec(v_d_40_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO(lean_object* v_S_44_, lean_object* v_d_45_, lean_object* v_dh_46_, lean_object* v_00_u03c4_47_, lean_object* v_xh_48_, lean_object* v_hdh_49_, lean_object* v_m_50_, lean_object* v_W_51_, lean_object* v_a_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_TensorEngine_Blocks_maskO___redArg(v_d_45_, v_W_51_, v_a_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskO___boxed(lean_object* v_S_54_, lean_object* v_d_55_, lean_object* v_dh_56_, lean_object* v_00_u03c4_57_, lean_object* v_xh_58_, lean_object* v_hdh_59_, lean_object* v_m_60_, lean_object* v_W_61_, lean_object* v_a_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Blocks_maskO(v_S_54_, v_d_55_, v_dh_56_, v_00_u03c4_57_, v_xh_58_, v_hdh_59_, v_m_60_, v_W_61_, v_a_62_);
lean_dec(v_m_60_);
lean_dec(v_xh_58_);
lean_dec(v_00_u03c4_57_);
lean_dec(v_dh_56_);
lean_dec(v_d_55_);
lean_dec(v_S_54_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter___redArg(lean_object* v_x_64_, lean_object* v_h__1_65_, lean_object* v_h__2_66_){
_start:
{
if (lean_obj_tag(v_x_64_) == 0)
{
lean_object* v_val_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_66_);
v_val_67_ = lean_ctor_get(v_x_64_, 0);
lean_inc(v_val_67_);
lean_dec_ref_known(v_x_64_, 1);
v___x_68_ = lean_apply_1(v_h__1_65_, v_val_67_);
return v___x_68_;
}
else
{
lean_object* v_val_69_; lean_object* v___x_70_; 
lean_dec(v_h__1_65_);
v_val_69_ = lean_ctor_get(v_x_64_, 0);
lean_inc(v_val_69_);
lean_dec_ref_known(v_x_64_, 1);
v___x_70_ = lean_apply_1(v_h__2_66_, v_val_69_);
return v___x_70_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter(lean_object* v_S_71_, lean_object* v_d_72_, lean_object* v_dh_73_, lean_object* v_00_u03c4_74_, lean_object* v_xh_75_, lean_object* v_hdh_76_, lean_object* v_m_77_, lean_object* v_motive_78_, lean_object* v_x_79_, lean_object* v_h__1_80_, lean_object* v_h__2_81_){
_start:
{
if (lean_obj_tag(v_x_79_) == 0)
{
lean_object* v_val_82_; lean_object* v___x_83_; 
lean_dec(v_h__2_81_);
v_val_82_ = lean_ctor_get(v_x_79_, 0);
lean_inc(v_val_82_);
lean_dec_ref_known(v_x_79_, 1);
v___x_83_ = lean_apply_1(v_h__1_80_, v_val_82_);
return v___x_83_;
}
else
{
lean_object* v_val_84_; lean_object* v___x_85_; 
lean_dec(v_h__1_80_);
v_val_84_ = lean_ctor_get(v_x_79_, 0);
lean_inc(v_val_84_);
lean_dec_ref_known(v_x_79_, 1);
v___x_85_ = lean_apply_1(v_h__2_81_, v_val_84_);
return v___x_85_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter___boxed(lean_object* v_S_86_, lean_object* v_d_87_, lean_object* v_dh_88_, lean_object* v_00_u03c4_89_, lean_object* v_xh_90_, lean_object* v_hdh_91_, lean_object* v_m_92_, lean_object* v_motive_93_, lean_object* v_x_94_, lean_object* v_h__1_95_, lean_object* v_h__2_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandOut_0__TensorEngine_Blocks_oSel_match__1_splitter(v_S_86_, v_d_87_, v_dh_88_, v_00_u03c4_89_, v_xh_90_, v_hdh_91_, v_m_92_, v_motive_93_, v_x_94_, v_h__1_95_, v_h__2_96_);
lean_dec(v_m_92_);
lean_dec(v_xh_90_);
lean_dec(v_00_u03c4_89_);
lean_dec(v_dh_88_);
lean_dec(v_d_87_);
lean_dec(v_S_86_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___redArg(lean_object* v_d_98_, lean_object* v_R_99_, lean_object* v_a_100_){
_start:
{
lean_object* v_fst_101_; lean_object* v___x_102_; lean_object* v___x_103_; uint8_t v___x_104_; 
v_fst_101_ = lean_ctor_get(v_a_100_, 0);
v___x_102_ = lean_unsigned_to_nat(3u);
v___x_103_ = lean_nat_add(v_d_98_, v___x_102_);
v___x_104_ = lean_nat_dec_eq(v_fst_101_, v___x_103_);
lean_dec(v___x_103_);
if (v___x_104_ == 0)
{
lean_object* v___x_105_; 
v___x_105_ = lean_apply_1(v_R_99_, v_a_100_);
return v___x_105_;
}
else
{
lean_object* v___x_106_; 
lean_dec_ref(v_a_100_);
lean_dec(v_R_99_);
v___x_106_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_106_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___redArg___boxed(lean_object* v_d_107_, lean_object* v_R_108_, lean_object* v_a_109_){
_start:
{
lean_object* v_res_110_; 
v_res_110_ = lp_TensorEngine_TensorEngine_Blocks_extO___redArg(v_d_107_, v_R_108_, v_a_109_);
lean_dec(v_d_107_);
return v_res_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO(lean_object* v_S_111_, lean_object* v_d_112_, lean_object* v_dh_113_, lean_object* v_00_u03c4_114_, lean_object* v_xh_115_, lean_object* v_hdh_116_, lean_object* v_m_117_, lean_object* v_R_118_, lean_object* v_a_119_){
_start:
{
lean_object* v___x_120_; 
v___x_120_ = lp_TensorEngine_TensorEngine_Blocks_extO___redArg(v_d_112_, v_R_118_, v_a_119_);
return v___x_120_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_extO___boxed(lean_object* v_S_121_, lean_object* v_d_122_, lean_object* v_dh_123_, lean_object* v_00_u03c4_124_, lean_object* v_xh_125_, lean_object* v_hdh_126_, lean_object* v_m_127_, lean_object* v_R_128_, lean_object* v_a_129_){
_start:
{
lean_object* v_res_130_; 
v_res_130_ = lp_TensorEngine_TensorEngine_Blocks_extO(v_S_121_, v_d_122_, v_dh_123_, v_00_u03c4_124_, v_xh_125_, v_hdh_126_, v_m_127_, v_R_128_, v_a_129_);
lean_dec(v_m_127_);
lean_dec(v_xh_125_);
lean_dec(v_00_u03c4_124_);
lean_dec(v_dh_123_);
lean_dec(v_d_122_);
lean_dec(v_S_121_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___redArg___lam__0(lean_object* v_Y_131_, lean_object* v_p_132_, lean_object* v_b_133_){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; 
v___x_134_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_134_, 0, v_b_133_);
lean_ctor_set(v___x_134_, 1, v_p_132_);
v___x_135_ = lean_apply_1(v_Y_131_, v___x_134_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___redArg(lean_object* v_H_136_, lean_object* v_Y_137_){
_start:
{
lean_object* v___f_138_; lean_object* v___x_139_; 
v___f_138_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_outH___redArg___lam__0), 3, 1);
lean_closure_set(v___f_138_, 0, v_Y_137_);
v___x_139_ = lean_apply_1(v_H_136_, v___f_138_);
return v___x_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH(lean_object* v_S_140_, lean_object* v_dh_141_, lean_object* v_H_142_, lean_object* v_Y_143_){
_start:
{
lean_object* v___x_144_; 
v___x_144_ = lp_TensorEngine_TensorEngine_Blocks_outH___redArg(v_H_142_, v_Y_143_);
return v___x_144_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_outH___boxed(lean_object* v_S_145_, lean_object* v_dh_146_, lean_object* v_H_147_, lean_object* v_Y_148_){
_start:
{
lean_object* v_res_149_; 
v_res_149_ = lp_TensorEngine_TensorEngine_Blocks_outH(v_S_145_, v_dh_146_, v_H_147_, v_Y_148_);
lean_dec(v_dh_146_);
lean_dec(v_S_145_);
return v_res_149_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandGen(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandOut(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandGen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
