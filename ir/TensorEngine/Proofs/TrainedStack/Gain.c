// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.Gain
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedDeep.Gauss public import TensorEngine.Proofs.TrainedStack.Muon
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__0(lean_object* v_g_1_, lean_object* v_G_2_, lean_object* v_W0_3_, lean_object* v_N_4_, lean_object* v_00_u03c9_5_, lean_object* v_i_6_, lean_object* v_j_7_){
_start:
{
lean_object* v_G_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___f_12_; lean_object* v___f_13_; 
v_G_8_ = lean_ctor_get(v_g_1_, 0);
lean_inc(v_G_8_);
lean_dec_ref(v_g_1_);
lean_inc_n(v_j_7_, 2);
lean_inc(v_i_6_);
lean_inc_n(v_00_u03c9_5_, 2);
lean_inc_n(v_N_4_, 2);
v___x_9_ = lean_apply_4(v_G_2_, v_N_4_, v_00_u03c9_5_, v_i_6_, v_j_7_);
v___x_10_ = lean_apply_4(v_W0_3_, v_N_4_, v_i_6_, v_j_7_, v_00_u03c9_5_);
v___x_11_ = lean_apply_3(v_G_8_, v_N_4_, v_00_u03c9_5_, v_j_7_);
v___f_12_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_12_, 0, v___x_10_);
lean_closure_set(v___f_12_, 1, v___x_11_);
v___f_13_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_13_, 0, v___x_9_);
lean_closure_set(v___f_13_, 1, v___f_12_);
return v___f_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__1(lean_object* v_g_14_, lean_object* v_00_u0394W_15_, lean_object* v_W0_16_, lean_object* v_N_17_, lean_object* v_00_u03c9_18_, lean_object* v_i_19_, lean_object* v_j_20_){
_start:
{
lean_object* v_00_u0394_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___f_25_; lean_object* v___f_26_; 
v_00_u0394_21_ = lean_ctor_get(v_g_14_, 1);
lean_inc(v_00_u0394_21_);
lean_dec_ref(v_g_14_);
lean_inc_n(v_j_20_, 2);
lean_inc(v_i_19_);
lean_inc_n(v_00_u03c9_18_, 2);
lean_inc_n(v_N_17_, 2);
v___x_22_ = lean_apply_4(v_00_u0394W_15_, v_N_17_, v_00_u03c9_18_, v_i_19_, v_j_20_);
v___x_23_ = lean_apply_4(v_W0_16_, v_N_17_, v_i_19_, v_j_20_, v_00_u03c9_18_);
v___x_24_ = lean_apply_3(v_00_u0394_21_, v_N_17_, v_00_u03c9_18_, v_j_20_);
v___f_25_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_25_, 0, v___x_23_);
lean_closure_set(v___f_25_, 1, v___x_24_);
v___f_26_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_26_, 0, v___x_22_);
lean_closure_set(v___f_26_, 1, v___f_25_);
return v___f_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg(lean_object* v_L_27_, lean_object* v_g_28_){
_start:
{
lean_object* v_kf_29_; lean_object* v_sd_30_; lean_object* v_W0_31_; lean_object* v_G_32_; lean_object* v_00_u0394W_33_; lean_object* v___x_35_; uint8_t v_isShared_36_; uint8_t v_isSharedCheck_42_; 
v_kf_29_ = lean_ctor_get(v_L_27_, 0);
v_sd_30_ = lean_ctor_get(v_L_27_, 1);
v_W0_31_ = lean_ctor_get(v_L_27_, 2);
v_G_32_ = lean_ctor_get(v_L_27_, 3);
v_00_u0394W_33_ = lean_ctor_get(v_L_27_, 4);
v_isSharedCheck_42_ = !lean_is_exclusive(v_L_27_);
if (v_isSharedCheck_42_ == 0)
{
v___x_35_ = v_L_27_;
v_isShared_36_ = v_isSharedCheck_42_;
goto v_resetjp_34_;
}
else
{
lean_inc(v_00_u0394W_33_);
lean_inc(v_G_32_);
lean_inc(v_W0_31_);
lean_inc(v_sd_30_);
lean_inc(v_kf_29_);
lean_dec(v_L_27_);
v___x_35_ = lean_box(0);
v_isShared_36_ = v_isSharedCheck_42_;
goto v_resetjp_34_;
}
v_resetjp_34_:
{
lean_object* v___f_37_; lean_object* v___f_38_; lean_object* v___x_40_; 
lean_inc_n(v_W0_31_, 2);
lean_inc_ref(v_g_28_);
v___f_37_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__0), 7, 3);
lean_closure_set(v___f_37_, 0, v_g_28_);
lean_closure_set(v___f_37_, 1, v_G_32_);
lean_closure_set(v___f_37_, 2, v_W0_31_);
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg___lam__1), 7, 3);
lean_closure_set(v___f_38_, 0, v_g_28_);
lean_closure_set(v___f_38_, 1, v_00_u0394W_33_);
lean_closure_set(v___f_38_, 2, v_W0_31_);
if (v_isShared_36_ == 0)
{
lean_ctor_set(v___x_35_, 4, v___f_38_);
lean_ctor_set(v___x_35_, 3, v___f_37_);
v___x_40_ = v___x_35_;
goto v_reusejp_39_;
}
else
{
lean_object* v_reuseFailAlloc_41_; 
v_reuseFailAlloc_41_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_41_, 0, v_kf_29_);
lean_ctor_set(v_reuseFailAlloc_41_, 1, v_sd_30_);
lean_ctor_set(v_reuseFailAlloc_41_, 2, v_W0_31_);
lean_ctor_set(v_reuseFailAlloc_41_, 3, v___f_37_);
lean_ctor_set(v_reuseFailAlloc_41_, 4, v___f_38_);
v___x_40_ = v_reuseFailAlloc_41_;
goto v_reusejp_39_;
}
v_reusejp_39_:
{
return v___x_40_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer(lean_object* v_00_u03a9_43_, lean_object* v_m_x27_44_, lean_object* v_nn_45_, lean_object* v_L_46_, lean_object* v_g_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg(v_L_46_, v_g_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___boxed(lean_object* v_00_u03a9_49_, lean_object* v_m_x27_50_, lean_object* v_nn_51_, lean_object* v_L_52_, lean_object* v_g_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer(v_00_u03a9_49_, v_m_x27_50_, v_nn_51_, v_L_52_, v_g_53_);
lean_dec_ref(v_nn_51_);
lean_dec_ref(v_m_x27_50_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg___lam__0(lean_object* v_Wa_55_, lean_object* v_gb_56_, lean_object* v_l_57_){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; 
lean_inc(v_l_57_);
v___x_58_ = lean_apply_1(v_Wa_55_, v_l_57_);
v___x_59_ = lean_apply_1(v_gb_56_, v_l_57_);
v___x_60_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg(v___x_58_, v___x_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg(lean_object* v_M_61_, lean_object* v_gb_62_, lean_object* v_gf_63_){
_start:
{
lean_object* v_X0_64_; lean_object* v_We_65_; lean_object* v_Wa_66_; lean_object* v_Wb_67_; lean_object* v_Wo_68_; lean_object* v_kres_69_; lean_object* v_eps_70_; lean_object* v___x_72_; uint8_t v_isShared_73_; uint8_t v_isSharedCheck_79_; 
v_X0_64_ = lean_ctor_get(v_M_61_, 0);
v_We_65_ = lean_ctor_get(v_M_61_, 1);
v_Wa_66_ = lean_ctor_get(v_M_61_, 2);
v_Wb_67_ = lean_ctor_get(v_M_61_, 3);
v_Wo_68_ = lean_ctor_get(v_M_61_, 4);
v_kres_69_ = lean_ctor_get(v_M_61_, 5);
v_eps_70_ = lean_ctor_get(v_M_61_, 6);
v_isSharedCheck_79_ = !lean_is_exclusive(v_M_61_);
if (v_isSharedCheck_79_ == 0)
{
v___x_72_ = v_M_61_;
v_isShared_73_ = v_isSharedCheck_79_;
goto v_resetjp_71_;
}
else
{
lean_inc(v_eps_70_);
lean_inc(v_kres_69_);
lean_inc(v_Wo_68_);
lean_inc(v_Wb_67_);
lean_inc(v_Wa_66_);
lean_inc(v_We_65_);
lean_inc(v_X0_64_);
lean_dec(v_M_61_);
v___x_72_ = lean_box(0);
v_isShared_73_ = v_isSharedCheck_79_;
goto v_resetjp_71_;
}
v_resetjp_71_:
{
lean_object* v___f_74_; lean_object* v___x_75_; lean_object* v___x_77_; 
v___f_74_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg___lam__0), 3, 2);
lean_closure_set(v___f_74_, 0, v_Wa_66_);
lean_closure_set(v___f_74_, 1, v_gb_62_);
v___x_75_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_absorbLayer___redArg(v_Wo_68_, v_gf_63_);
if (v_isShared_73_ == 0)
{
lean_ctor_set(v___x_72_, 4, v___x_75_);
lean_ctor_set(v___x_72_, 2, v___f_74_);
v___x_77_ = v___x_72_;
goto v_reusejp_76_;
}
else
{
lean_object* v_reuseFailAlloc_78_; 
v_reuseFailAlloc_78_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_78_, 0, v_X0_64_);
lean_ctor_set(v_reuseFailAlloc_78_, 1, v_We_65_);
lean_ctor_set(v_reuseFailAlloc_78_, 2, v___f_74_);
lean_ctor_set(v_reuseFailAlloc_78_, 3, v_Wb_67_);
lean_ctor_set(v_reuseFailAlloc_78_, 4, v___x_75_);
lean_ctor_set(v_reuseFailAlloc_78_, 5, v_kres_69_);
lean_ctor_set(v_reuseFailAlloc_78_, 6, v_eps_70_);
v___x_77_ = v_reuseFailAlloc_78_;
goto v_reusejp_76_;
}
v_reusejp_76_:
{
return v___x_77_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb(lean_object* v_00_u03a9_80_, lean_object* v_d0_81_, lean_object* v_n_82_, lean_object* v_m_83_, lean_object* v_d3_84_, lean_object* v_M_85_, lean_object* v_gb_86_, lean_object* v_gf_87_){
_start:
{
lean_object* v___x_88_; 
v___x_88_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___redArg(v_M_85_, v_gb_86_, v_gf_87_);
return v___x_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb___boxed(lean_object* v_00_u03a9_89_, lean_object* v_d0_90_, lean_object* v_n_91_, lean_object* v_m_92_, lean_object* v_d3_93_, lean_object* v_M_94_, lean_object* v_gb_95_, lean_object* v_gf_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNNet_absorb(v_00_u03a9_89_, v_d0_90_, v_n_91_, v_m_92_, v_d3_93_, v_M_94_, v_gb_95_, v_gf_96_);
lean_dec_ref(v_d3_93_);
lean_dec_ref(v_m_92_);
lean_dec_ref(v_n_91_);
lean_dec_ref(v_d0_90_);
return v_res_97_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Gauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_Muon(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_Gain(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_Muon(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
