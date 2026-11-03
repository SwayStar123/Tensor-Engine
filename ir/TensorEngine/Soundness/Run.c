// Lean compiler output
// Module: TensorEngine.Soundness.Run
// Imports: public import Init public meta import Init public import Mathlib.Basic.Real.Sign public import TensorEngine.Soundness.GaussLayer2 public import TensorEngine.Soundness.Resp public import TensorEngine.Proofs.UpdatesBasic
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
lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__5(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__0(lean_object* v_i_1_, lean_object* v_W_2_, lean_object* v_u_x27_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
lean_inc(v_j_4_);
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v_i_1_);
lean_ctor_set(v___x_5_, 1, v_j_4_);
v___x_6_ = lean_apply_1(v_W_2_, v___x_5_);
v___x_7_ = lean_apply_1(v_u_x27_3_, v_j_4_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1(lean_object* v_W_9_, lean_object* v_n_10_, lean_object* v_x_11_, lean_object* v_x_12_, lean_object* v_u_x27_13_, lean_object* v_i_14_){
_start:
{
lean_object* v___f_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
v___f_15_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__0), 4, 3);
lean_closure_set(v___f_15_, 0, v_i_14_);
lean_closure_set(v___f_15_, 1, v_W_9_);
lean_closure_set(v___f_15_, 2, v_u_x27_13_);
v___x_16_ = l_List_finRange(v_n_10_);
v___x_17_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_16_, v___f_15_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1___boxed(lean_object* v_W_18_, lean_object* v_n_19_, lean_object* v_x_20_, lean_object* v_x_21_, lean_object* v_u_x27_22_, lean_object* v_i_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1(v_W_18_, v_n_19_, v_x_20_, v_x_21_, v_u_x27_22_, v_i_23_);
lean_dec(v_x_21_);
lean_dec(v_x_20_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__2(lean_object* v_j_25_, lean_object* v_W_26_, lean_object* v_y_27_, lean_object* v_i_28_){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; 
lean_inc(v_i_28_);
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v_i_28_);
lean_ctor_set(v___x_29_, 1, v_j_25_);
v___x_30_ = lean_apply_1(v_W_26_, v___x_29_);
v___x_31_ = lean_apply_1(v_y_27_, v_i_28_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_30_);
lean_closure_set(v___f_32_, 1, v___x_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3(lean_object* v_W_33_, lean_object* v_n_34_, lean_object* v_x_35_, lean_object* v_y_36_, lean_object* v_j_37_){
_start:
{
lean_object* v___f_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__2), 4, 3);
lean_closure_set(v___f_38_, 0, v_j_37_);
lean_closure_set(v___f_38_, 1, v_W_33_);
lean_closure_set(v___f_38_, 2, v_y_36_);
v___x_39_ = l_List_finRange(v_n_34_);
v___x_40_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_39_, v___f_38_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3___boxed(lean_object* v_W_41_, lean_object* v_n_42_, lean_object* v_x_43_, lean_object* v_y_44_, lean_object* v_j_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3(v_W_41_, v_n_42_, v_x_43_, v_y_44_, v_j_45_);
lean_dec(v_x_43_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__4(lean_object* v_i_47_, lean_object* v_W_48_, lean_object* v_u_49_, lean_object* v_j_50_){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___f_54_; 
lean_inc(v_j_50_);
v___x_51_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_51_, 0, v_i_47_);
lean_ctor_set(v___x_51_, 1, v_j_50_);
v___x_52_ = lean_apply_1(v_W_48_, v___x_51_);
v___x_53_ = lean_apply_1(v_u_49_, v_j_50_);
v___f_54_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_54_, 0, v___x_52_);
lean_closure_set(v___f_54_, 1, v___x_53_);
return v___f_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses___lam__5(lean_object* v_W_55_, lean_object* v_n_56_, lean_object* v_u_57_, lean_object* v_i_58_){
_start:
{
lean_object* v___f_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__4), 4, 3);
lean_closure_set(v___f_59_, 0, v_i_58_);
lean_closure_set(v___f_59_, 1, v_W_55_);
lean_closure_set(v___f_59_, 2, v_u_57_);
v___x_60_ = l_List_finRange(v_n_56_);
v___x_61_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_60_, v___f_59_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_matUses(lean_object* v_n_62_, lean_object* v_W_63_){
_start:
{
lean_object* v___f_64_; lean_object* v___f_65_; lean_object* v___f_66_; lean_object* v___x_67_; 
lean_inc_n(v_n_62_, 2);
lean_inc_n(v_W_63_, 2);
v___f_64_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__1___boxed), 6, 2);
lean_closure_set(v___f_64_, 0, v_W_63_);
lean_closure_set(v___f_64_, 1, v_n_62_);
v___f_65_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__3___boxed), 5, 2);
lean_closure_set(v___f_65_, 0, v_W_63_);
lean_closure_set(v___f_65_, 1, v_n_62_);
v___f_66_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_matUses___lam__5), 4, 2);
lean_closure_set(v___f_66_, 0, v_W_63_);
lean_closure_set(v___f_66_, 1, v_n_62_);
v___x_67_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_67_, 0, v___f_66_);
lean_ctor_set(v___x_67_, 1, v___f_65_);
lean_ctor_set(v___x_67_, 2, v___f_64_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0(lean_object* v_a_68_, lean_object* v_x_69_, lean_object* v___y_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lean_apply_1(v_a_68_, v___y_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0___boxed(lean_object* v_a_72_, lean_object* v_x_73_, lean_object* v___y_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0(v_a_72_, v_x_73_, v___y_74_);
lean_dec(v_x_73_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1(lean_object* v_b_76_, lean_object* v_x_77_, lean_object* v_x_78_, lean_object* v___y_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lean_apply_1(v_b_76_, v___y_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1___boxed(lean_object* v_b_81_, lean_object* v_x_82_, lean_object* v_x_83_, lean_object* v___y_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1(v_b_81_, v_x_82_, v_x_83_, v___y_84_);
lean_dec(v_x_83_);
lean_dec(v_x_82_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2(lean_object* v_c_86_, lean_object* v_x_87_, lean_object* v_x_88_, lean_object* v_x_89_, lean_object* v___y_90_){
_start:
{
lean_object* v___x_91_; 
v___x_91_ = lean_apply_1(v_c_86_, v___y_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2___boxed(lean_object* v_c_92_, lean_object* v_x_93_, lean_object* v_x_94_, lean_object* v_x_95_, lean_object* v___y_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2(v_c_92_, v_x_93_, v_x_94_, v_x_95_, v___y_96_);
lean_dec(v_x_95_);
lean_dec(v_x_94_);
lean_dec(v_x_93_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg(lean_object* v_a_98_, lean_object* v_b_99_, lean_object* v_c_100_){
_start:
{
lean_object* v___f_101_; lean_object* v___f_102_; lean_object* v___f_103_; lean_object* v___x_104_; 
v___f_101_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_101_, 0, v_a_98_);
v___f_102_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__1___boxed), 4, 1);
lean_closure_set(v___f_102_, 0, v_b_99_);
v___f_103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg___lam__2___boxed), 5, 1);
lean_closure_set(v___f_103_, 0, v_c_100_);
v___x_104_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_104_, 0, v___f_101_);
lean_ctor_set(v___x_104_, 1, v___f_102_);
lean_ctor_set(v___x_104_, 2, v___f_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses(lean_object* v_n_105_, lean_object* v_a_106_, lean_object* v_b_107_, lean_object* v_c_108_){
_start:
{
lean_object* v___x_109_; 
v___x_109_ = lp_TensorEngine_TensorEngine_Soundness_fixUses___redArg(v_a_106_, v_b_107_, v_c_108_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_fixUses___boxed(lean_object* v_n_110_, lean_object* v_a_111_, lean_object* v_b_112_, lean_object* v_c_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_TensorEngine_Soundness_fixUses(v_n_110_, v_a_111_, v_b_112_, v_c_113_);
lean_dec(v_n_110_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___redArg(lean_object* v_x_115_, lean_object* v_h__1_116_, lean_object* v_h__2_117_){
_start:
{
lean_object* v_zero_118_; uint8_t v_isZero_119_; 
v_zero_118_ = lean_unsigned_to_nat(0u);
v_isZero_119_ = lean_nat_dec_eq(v_x_115_, v_zero_118_);
if (v_isZero_119_ == 1)
{
lean_object* v___x_120_; lean_object* v___x_121_; 
lean_dec(v_h__2_117_);
v___x_120_ = lean_box(0);
v___x_121_ = lean_apply_1(v_h__1_116_, v___x_120_);
return v___x_121_;
}
else
{
lean_object* v_one_122_; lean_object* v_n_123_; lean_object* v___x_124_; 
lean_dec(v_h__1_116_);
v_one_122_ = lean_unsigned_to_nat(1u);
v_n_123_ = lean_nat_sub(v_x_115_, v_one_122_);
v___x_124_ = lean_apply_1(v_h__2_117_, v_n_123_);
return v___x_124_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___redArg___boxed(lean_object* v_x_125_, lean_object* v_h__1_126_, lean_object* v_h__2_127_){
_start:
{
lean_object* v_res_128_; 
v_res_128_ = lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___redArg(v_x_125_, v_h__1_126_, v_h__2_127_);
lean_dec(v_x_125_);
return v_res_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter(lean_object* v_motive_129_, lean_object* v_x_130_, lean_object* v_h__1_131_, lean_object* v_h__2_132_){
_start:
{
lean_object* v_zero_133_; uint8_t v_isZero_134_; 
v_zero_133_ = lean_unsigned_to_nat(0u);
v_isZero_134_ = lean_nat_dec_eq(v_x_130_, v_zero_133_);
if (v_isZero_134_ == 1)
{
lean_object* v___x_135_; lean_object* v___x_136_; 
lean_dec(v_h__2_132_);
v___x_135_ = lean_box(0);
v___x_136_ = lean_apply_1(v_h__1_131_, v___x_135_);
return v___x_136_;
}
else
{
lean_object* v_one_137_; lean_object* v_n_138_; lean_object* v___x_139_; 
lean_dec(v_h__1_131_);
v_one_137_ = lean_unsigned_to_nat(1u);
v_n_138_ = lean_nat_sub(v_x_130_, v_one_137_);
v___x_139_ = lean_apply_1(v_h__2_132_, v_n_138_);
return v___x_139_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter___boxed(lean_object* v_motive_140_, lean_object* v_x_141_, lean_object* v_h__1_142_, lean_object* v_h__2_143_){
_start:
{
lean_object* v_res_144_; 
v_res_144_ = lp_TensorEngine___private_TensorEngine_Soundness_Run_0__TensorEngine_Soundness_runH_match__1_splitter(v_motive_140_, v_x_141_, v_h__1_142_, v_h__2_143_);
lean_dec(v_x_141_);
return v_res_144_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Sign(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GaussLayer2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Resp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UpdatesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Run(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Sign(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GaussLayer2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Resp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UpdatesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
