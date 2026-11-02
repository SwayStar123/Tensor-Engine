// Lean compiler output
// Module: TensorEngine.Proofs.AdamPositions.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real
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
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posGamma___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posGamma(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg___lam__0(lean_object* v_a_1_, lean_object* v_Z_2_, lean_object* v_00_u03c9_3_, lean_object* v_l_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
lean_inc(v_l_4_);
v___x_5_ = lean_apply_1(v_a_1_, v_l_4_);
v___x_6_ = lean_apply_2(v_Z_2_, v_l_4_, v_00_u03c9_3_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0(lean_object* v_s_9_){
_start:
{
lean_object* v___f_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___f_10_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0___closed__0));
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_12_ = l_List_foldrTR___redArg(v___f_10_, v___x_11_, v_s_9_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(lean_object* v_s_13_, lean_object* v_f_14_){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_15_ = lp_mathlib_Multiset_map___redArg(v_f_14_, v_s_13_);
v___x_16_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0_spec__0(v___x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg(lean_object* v_R_17_, lean_object* v_a_18_, lean_object* v_Z_19_, lean_object* v_00_u03c9_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg___lam__0), 4, 3);
lean_closure_set(v___f_21_, 0, v_a_18_);
lean_closure_set(v___f_21_, 1, v_Z_19_);
lean_closure_set(v___f_21_, 2, v_00_u03c9_20_);
v___x_22_ = l_List_finRange(v_R_17_);
v___x_23_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_22_, v___f_21_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_lin(lean_object* v_00_u03a9_24_, lean_object* v_R_25_, lean_object* v_a_26_, lean_object* v_Z_27_, lean_object* v_00_u03c9_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_TensorEngine_AdamPositions_lin___redArg(v_R_25_, v_a_26_, v_Z_27_, v_00_u03c9_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0(lean_object* v_00_u03b9_30_, lean_object* v_s_31_, lean_object* v_f_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v_s_31_, v_f_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg___lam__0(lean_object* v_A_34_, lean_object* v_k_35_, lean_object* v_k_x27_36_, lean_object* v_l_37_){
_start:
{
lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___f_40_; 
lean_inc(v_A_34_);
lean_inc(v_l_37_);
v___x_38_ = lean_apply_2(v_A_34_, v_k_35_, v_l_37_);
v___x_39_ = lean_apply_2(v_A_34_, v_k_x27_36_, v_l_37_);
v___f_40_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_40_, 0, v___x_38_);
lean_closure_set(v___f_40_, 1, v___x_39_);
return v___f_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg(lean_object* v_R_41_, lean_object* v_A_42_, lean_object* v_k_43_, lean_object* v_k_x27_44_){
_start:
{
lean_object* v___f_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___f_45_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg___lam__0), 4, 3);
lean_closure_set(v___f_45_, 0, v_A_42_);
lean_closure_set(v___f_45_, 1, v_k_43_);
lean_closure_set(v___f_45_, 2, v_k_x27_44_);
v___x_46_ = l_List_finRange(v_R_41_);
v___x_47_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_46_, v___f_45_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram(lean_object* v_K_48_, lean_object* v_R_49_, lean_object* v_A_50_, lean_object* v_k_51_, lean_object* v_k_x27_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg(v_R_49_, v_A_50_, v_k_51_, v_k_x27_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gram___boxed(lean_object* v_K_54_, lean_object* v_R_55_, lean_object* v_A_56_, lean_object* v_k_57_, lean_object* v_k_x27_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_AdamPositions_gram(v_K_54_, v_R_55_, v_A_56_, v_k_57_, v_k_x27_58_);
lean_dec(v_K_54_);
return v_res_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg___lam__0(lean_object* v_g_60_, lean_object* v_A_61_, lean_object* v_l_62_, lean_object* v_k_63_){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___f_66_; 
lean_inc(v_k_63_);
v___x_64_ = lean_apply_1(v_g_60_, v_k_63_);
v___x_65_ = lean_apply_2(v_A_61_, v_k_63_, v_l_62_);
v___f_66_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_66_, 0, v___x_64_);
lean_closure_set(v___f_66_, 1, v___x_65_);
return v___f_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg(lean_object* v_K_67_, lean_object* v_A_68_, lean_object* v_g_69_, lean_object* v_l_70_){
_start:
{
lean_object* v___f_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___f_71_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg___lam__0), 4, 3);
lean_closure_set(v___f_71_, 0, v_g_69_);
lean_closure_set(v___f_71_, 1, v_A_68_);
lean_closure_set(v___f_71_, 2, v_l_70_);
v___x_72_ = l_List_finRange(v_K_67_);
v___x_73_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_72_, v___f_71_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec(lean_object* v_K_74_, lean_object* v_R_75_, lean_object* v_A_76_, lean_object* v_g_77_, lean_object* v_l_78_){
_start:
{
lean_object* v___x_79_; 
v___x_79_ = lp_TensorEngine_TensorEngine_AdamPositions_gradVec___redArg(v_K_74_, v_A_76_, v_g_77_, v_l_78_);
return v___x_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_gradVec___boxed(lean_object* v_K_80_, lean_object* v_R_81_, lean_object* v_A_82_, lean_object* v_g_83_, lean_object* v_l_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_TensorEngine_AdamPositions_gradVec(v_K_80_, v_R_81_, v_A_82_, v_g_83_, v_l_84_);
lean_dec(v_R_81_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posGamma___lam__0(lean_object* v_g_86_, lean_object* v_R_87_, lean_object* v_A_88_, lean_object* v_q_89_, lean_object* v_k_90_){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___f_93_; 
lean_inc(v_k_90_);
v___x_91_ = lean_apply_1(v_g_86_, v_k_90_);
v___x_92_ = lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg(v_R_87_, v_A_88_, v_q_89_, v_k_90_);
v___f_93_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_93_, 0, v___x_91_);
lean_closure_set(v___f_93_, 1, v___x_92_);
return v___f_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posGamma(lean_object* v_K_94_, lean_object* v_R_95_, lean_object* v_A_96_, lean_object* v_g_97_, lean_object* v_q_98_){
_start:
{
lean_object* v___f_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___f_99_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_posGamma___lam__0), 5, 4);
lean_closure_set(v___f_99_, 0, v_g_97_);
lean_closure_set(v___f_99_, 1, v_R_95_);
lean_closure_set(v___f_99_, 2, v_A_96_);
lean_closure_set(v___f_99_, 3, v_q_98_);
v___x_100_ = l_List_finRange(v_K_94_);
v___x_101_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_100_, v___f_99_);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__0(lean_object* v_g_102_, lean_object* v_k_103_, lean_object* v_R_104_, lean_object* v_A_105_, lean_object* v_k_x27_106_){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___f_109_; lean_object* v___x_110_; lean_object* v___f_111_; 
lean_inc(v_g_102_);
lean_inc(v_k_103_);
v___x_107_ = lean_apply_1(v_g_102_, v_k_103_);
lean_inc(v_k_x27_106_);
v___x_108_ = lean_apply_1(v_g_102_, v_k_x27_106_);
v___f_109_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_109_, 0, v___x_107_);
lean_closure_set(v___f_109_, 1, v___x_108_);
v___x_110_ = lp_TensorEngine_TensorEngine_AdamPositions_gram___redArg(v_R_104_, v_A_105_, v_k_103_, v_k_x27_106_);
v___f_111_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_111_, 0, v___f_109_);
lean_closure_set(v___f_111_, 1, v___x_110_);
return v___f_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__1(lean_object* v_g_112_, lean_object* v_R_113_, lean_object* v_A_114_, lean_object* v___x_115_, lean_object* v_k_116_){
_start:
{
lean_object* v___f_117_; lean_object* v___x_118_; 
v___f_117_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__0), 5, 4);
lean_closure_set(v___f_117_, 0, v_g_112_);
lean_closure_set(v___f_117_, 1, v_k_116_);
lean_closure_set(v___f_117_, 2, v_R_113_);
lean_closure_set(v___f_117_, 3, v_A_114_);
v___x_118_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_115_, v___f_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_posVar(lean_object* v_K_119_, lean_object* v_R_120_, lean_object* v_A_121_, lean_object* v_g_122_){
_start:
{
lean_object* v___x_123_; lean_object* v___f_124_; lean_object* v___x_125_; 
v___x_123_ = l_List_finRange(v_K_119_);
lean_inc(v___x_123_);
v___f_124_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamPositions_posVar___lam__1), 5, 4);
lean_closure_set(v___f_124_, 0, v_g_122_);
lean_closure_set(v___f_124_, 1, v_R_120_);
lean_closure_set(v___f_124_, 2, v_A_121_);
lean_closure_set(v___f_124_, 3, v___x_123_);
v___x_125_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_AdamPositions_lin_spec__0___redArg(v___x_123_, v___f_124_);
return v___x_125_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamPositions_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
