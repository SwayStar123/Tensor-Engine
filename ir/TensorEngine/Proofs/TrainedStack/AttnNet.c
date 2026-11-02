// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.AttnNet
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.TrainedStack.AttnQK public import TensorEngine.Proofs.TrainedStack.AdamW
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1___redArg(lean_object* v_g_1_, lean_object* v_N_2_, lean_object* v_00_u03c9_3_, lean_object* v_a_4_){
_start:
{
lean_object* v_G_5_; lean_object* v_00_u0394_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; lean_object* v___x_10_; lean_object* v___f_11_; 
v_G_5_ = lean_ctor_get(v_g_1_, 0);
lean_inc(v_G_5_);
v_00_u0394_6_ = lean_ctor_get(v_g_1_, 1);
lean_inc(v_00_u0394_6_);
lean_dec_ref(v_g_1_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_inc(v_a_4_);
lean_inc(v_00_u03c9_3_);
lean_inc(v_N_2_);
v___x_8_ = lean_apply_3(v_G_5_, v_N_2_, v_00_u03c9_3_, v_a_4_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_7_);
lean_closure_set(v___f_9_, 1, v___x_8_);
v___x_10_ = lean_apply_3(v_00_u0394_6_, v_N_2_, v_00_u03c9_3_, v_a_4_);
v___f_11_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_11_, 0, v___f_9_);
lean_closure_set(v___f_11_, 1, v___x_10_);
return v___f_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1(lean_object* v_00_u03a9_12_, lean_object* v_m_13_, lean_object* v_g_14_, lean_object* v_N_15_, lean_object* v_00_u03c9_16_, lean_object* v_a_17_){
_start:
{
lean_object* v___x_18_; 
v___x_18_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1___redArg(v_g_14_, v_N_15_, v_00_u03c9_16_, v_a_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1___boxed(lean_object* v_00_u03a9_19_, lean_object* v_m_20_, lean_object* v_g_21_, lean_object* v_N_22_, lean_object* v_00_u03c9_23_, lean_object* v_a_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_gain1(v_00_u03a9_19_, v_m_20_, v_g_21_, v_N_22_, v_00_u03c9_23_, v_a_24_);
lean_dec_ref(v_m_20_);
return v_res_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained___redArg(lean_object* v_L_26_, lean_object* v_N_27_, lean_object* v_00_u03c9_28_, lean_object* v_a_29_, lean_object* v_b_30_){
_start:
{
lean_object* v_G_31_; lean_object* v_00_u0394W_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___f_35_; lean_object* v___x_36_; lean_object* v___f_37_; 
v_G_31_ = lean_ctor_get(v_L_26_, 3);
lean_inc(v_G_31_);
v_00_u0394W_32_ = lean_ctor_get(v_L_26_, 4);
lean_inc(v_00_u0394W_32_);
lean_inc_n(v_b_30_, 2);
lean_inc_n(v_a_29_, 2);
lean_inc_n(v_00_u03c9_28_, 2);
lean_inc_n(v_N_27_, 2);
v___x_33_ = lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___redArg(v_L_26_, v_N_27_, v_00_u03c9_28_, v_a_29_, v_b_30_);
v___x_34_ = lean_apply_4(v_G_31_, v_N_27_, v_00_u03c9_28_, v_a_29_, v_b_30_);
v___f_35_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_35_, 0, v___x_33_);
lean_closure_set(v___f_35_, 1, v___x_34_);
v___x_36_ = lean_apply_4(v_00_u0394W_32_, v_N_27_, v_00_u03c9_28_, v_a_29_, v_b_30_);
v___f_37_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_37_, 0, v___f_35_);
lean_closure_set(v___f_37_, 1, v___x_36_);
return v___f_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained(lean_object* v_00_u03a9_38_, lean_object* v_m_39_, lean_object* v_nn_40_, lean_object* v_L_41_, lean_object* v_N_42_, lean_object* v_00_u03c9_43_, lean_object* v_a_44_, lean_object* v_b_45_){
_start:
{
lean_object* v___x_46_; 
v___x_46_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained___redArg(v_L_41_, v_N_42_, v_00_u03c9_43_, v_a_44_, v_b_45_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained___boxed(lean_object* v_00_u03a9_47_, lean_object* v_m_48_, lean_object* v_nn_49_, lean_object* v_L_50_, lean_object* v_N_51_, lean_object* v_00_u03c9_52_, lean_object* v_a_53_, lean_object* v_b_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_trained(v_00_u03a9_47_, v_m_48_, v_nn_49_, v_L_50_, v_N_51_, v_00_u03c9_52_, v_a_53_, v_b_54_);
lean_dec_ref(v_nn_49_);
lean_dec_ref(v_m_48_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg___redArg(lean_object* v_Ma_56_, lean_object* v_eps_57_, lean_object* v_N_58_, lean_object* v_l_59_){
_start:
{
lean_object* v_Wq_60_; lean_object* v_Wk_61_; lean_object* v_Wv_62_; lean_object* v_Wo_63_; lean_object* v_00_u03ba_64_; lean_object* v___x_65_; lean_object* v_kf_66_; lean_object* v___x_67_; lean_object* v_kf_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v_kf_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v_kf_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; 
v_Wq_60_ = lean_ctor_get(v_Ma_56_, 0);
lean_inc_ref(v_Wq_60_);
v_Wk_61_ = lean_ctor_get(v_Ma_56_, 1);
lean_inc_ref(v_Wk_61_);
v_Wv_62_ = lean_ctor_get(v_Ma_56_, 2);
lean_inc_ref(v_Wv_62_);
v_Wo_63_ = lean_ctor_get(v_Ma_56_, 3);
lean_inc_ref(v_Wo_63_);
v_00_u03ba_64_ = lean_ctor_get(v_Ma_56_, 8);
lean_inc(v_00_u03ba_64_);
lean_dec_ref(v_Ma_56_);
lean_inc_n(v_l_59_, 3);
v___x_65_ = lean_apply_1(v_Wq_60_, v_l_59_);
v_kf_66_ = lean_ctor_get(v___x_65_, 0);
lean_inc(v_kf_66_);
lean_dec_ref(v___x_65_);
v___x_67_ = lean_apply_1(v_Wk_61_, v_l_59_);
v_kf_68_ = lean_ctor_get(v___x_67_, 0);
lean_inc(v_kf_68_);
lean_dec_ref(v___x_67_);
lean_inc_n(v_N_58_, 4);
v___x_69_ = lean_apply_1(v_00_u03ba_64_, v_N_58_);
v___x_70_ = lean_apply_1(v_Wv_62_, v_l_59_);
v_kf_71_ = lean_ctor_get(v___x_70_, 0);
lean_inc(v_kf_71_);
lean_dec_ref(v___x_70_);
v___x_72_ = lean_apply_1(v_kf_66_, v_N_58_);
v___x_73_ = lean_apply_1(v_Wo_63_, v_l_59_);
v_kf_74_ = lean_ctor_get(v___x_73_, 0);
lean_inc(v_kf_74_);
lean_dec_ref(v___x_73_);
v___x_75_ = lean_apply_1(v_kf_68_, v_N_58_);
v___x_76_ = lean_apply_1(v_kf_71_, v_N_58_);
v___x_77_ = lean_apply_1(v_kf_74_, v_N_58_);
v___x_78_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_78_, 0, v_eps_57_);
lean_ctor_set(v___x_78_, 1, v___x_69_);
lean_ctor_set(v___x_78_, 2, v___x_72_);
lean_ctor_set(v___x_78_, 3, v___x_75_);
lean_ctor_set(v___x_78_, 4, v___x_76_);
lean_ctor_set(v___x_78_, 5, v___x_77_);
return v___x_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg(lean_object* v_00_u03a9_79_, lean_object* v_n_80_, lean_object* v_D_81_, lean_object* v_H_82_, lean_object* v_Ma_83_, lean_object* v_eps_84_, lean_object* v_N_85_, lean_object* v_l_86_){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg___redArg(v_Ma_83_, v_eps_84_, v_N_85_, v_l_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg___boxed(lean_object* v_00_u03a9_88_, lean_object* v_n_89_, lean_object* v_D_90_, lean_object* v_H_91_, lean_object* v_Ma_92_, lean_object* v_eps_93_, lean_object* v_N_94_, lean_object* v_l_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNAttn_cfg(v_00_u03a9_88_, v_n_89_, v_D_90_, v_H_91_, v_Ma_92_, v_eps_93_, v_N_94_, v_l_95_);
lean_dec(v_H_91_);
lean_dec_ref(v_D_90_);
lean_dec_ref(v_n_89_);
return v_res_96_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnQK(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AdamW(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnNet(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnQK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AdamW(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
