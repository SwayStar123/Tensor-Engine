// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Ops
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(lean_object* v_S_1_, lean_object* v_k_2_){
_start:
{
lean_object* v_dO_3_; lean_object* v_dI_4_; lean_object* v_mat_5_; lean_object* v_tr_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
v_dO_3_ = lean_ctor_get(v_S_1_, 1);
lean_inc_ref(v_dO_3_);
v_dI_4_ = lean_ctor_get(v_S_1_, 2);
lean_inc_ref(v_dI_4_);
v_mat_5_ = lean_ctor_get(v_S_1_, 3);
lean_inc_ref(v_mat_5_);
v_tr_6_ = lean_ctor_get(v_S_1_, 4);
lean_inc_ref(v_tr_6_);
lean_dec_ref(v_S_1_);
lean_inc(v_k_2_);
v___x_7_ = lean_apply_1(v_tr_6_, v_k_2_);
v___x_8_ = lean_unbox(v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; lean_object* v___x_10_; 
lean_dec_ref(v_dI_4_);
v___x_9_ = lean_apply_1(v_mat_5_, v_k_2_);
v___x_10_ = lean_apply_1(v_dO_3_, v___x_9_);
return v___x_10_;
}
else
{
lean_object* v___x_11_; lean_object* v___x_12_; 
lean_dec_ref(v_dO_3_);
v___x_11_ = lean_apply_1(v_mat_5_, v_k_2_);
v___x_12_ = lean_apply_1(v_dI_4_, v___x_11_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD(lean_object* v_D_13_, lean_object* v_S_14_, lean_object* v_k_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(v_S_14_, v_k_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___boxed(lean_object* v_D_17_, lean_object* v_S_18_, lean_object* v_k_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Blocks_Spec_outD(v_D_17_, v_S_18_, v_k_19_);
lean_dec(v_D_17_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(lean_object* v_S_21_, lean_object* v_k_22_){
_start:
{
lean_object* v_dO_23_; lean_object* v_dI_24_; lean_object* v_mat_25_; lean_object* v_tr_26_; lean_object* v___x_27_; uint8_t v___x_28_; 
v_dO_23_ = lean_ctor_get(v_S_21_, 1);
lean_inc_ref(v_dO_23_);
v_dI_24_ = lean_ctor_get(v_S_21_, 2);
lean_inc_ref(v_dI_24_);
v_mat_25_ = lean_ctor_get(v_S_21_, 3);
lean_inc_ref(v_mat_25_);
v_tr_26_ = lean_ctor_get(v_S_21_, 4);
lean_inc_ref(v_tr_26_);
lean_dec_ref(v_S_21_);
lean_inc(v_k_22_);
v___x_27_ = lean_apply_1(v_tr_26_, v_k_22_);
v___x_28_ = lean_unbox(v___x_27_);
if (v___x_28_ == 0)
{
lean_object* v___x_29_; lean_object* v___x_30_; 
lean_dec_ref(v_dO_23_);
v___x_29_ = lean_apply_1(v_mat_25_, v_k_22_);
v___x_30_ = lean_apply_1(v_dI_24_, v___x_29_);
return v___x_30_;
}
else
{
lean_object* v___x_31_; lean_object* v___x_32_; 
lean_dec_ref(v_dI_24_);
v___x_31_ = lean_apply_1(v_mat_25_, v_k_22_);
v___x_32_ = lean_apply_1(v_dO_23_, v___x_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD(lean_object* v_D_33_, lean_object* v_S_34_, lean_object* v_k_35_){
_start:
{
lean_object* v___x_36_; 
v___x_36_ = lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(v_S_34_, v_k_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___boxed(lean_object* v_D_37_, lean_object* v_S_38_, lean_object* v_k_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Blocks_Spec_inD(v_D_37_, v_S_38_, v_k_39_);
lean_dec(v_D_37_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___redArg(lean_object* v_Wd_41_, lean_object* v_w_42_, lean_object* v_p_43_, lean_object* v_q_44_){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_45_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_45_, 0, v_p_43_);
lean_ctor_set(v___x_45_, 1, v_q_44_);
v___x_46_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_46_, 0, v_w_42_);
lean_ctor_set(v___x_46_, 1, v___x_45_);
v___x_47_ = lean_apply_1(v_Wd_41_, v___x_46_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk(lean_object* v_D_48_, lean_object* v_S_49_, lean_object* v_m_50_, lean_object* v_Wd_51_, lean_object* v_w_52_, lean_object* v_p_53_, lean_object* v_q_54_){
_start:
{
lean_object* v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Blocks_wblk___redArg(v_Wd_51_, v_w_52_, v_p_53_, v_q_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___boxed(lean_object* v_D_56_, lean_object* v_S_57_, lean_object* v_m_58_, lean_object* v_Wd_59_, lean_object* v_w_60_, lean_object* v_p_61_, lean_object* v_q_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Blocks_wblk(v_D_56_, v_S_57_, v_m_58_, v_Wd_59_, v_w_60_, v_p_61_, v_q_62_);
lean_dec(v_m_58_);
lean_dec_ref(v_S_57_);
lean_dec(v_D_56_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg(lean_object* v_D_64_, lean_object* v_d_65_, lean_object* v_f_66_, lean_object* v_i_67_){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v_toFun_70_; lean_object* v___x_71_; lean_object* v_fst_72_; lean_object* v_snd_73_; uint8_t v___x_74_; 
v___x_68_ = lp_mathlib_finProdFinEquiv___redArg(v_d_65_);
v___x_69_ = lp_mathlib_Equiv_symm___redArg(v___x_68_);
v_toFun_70_ = lean_ctor_get(v___x_69_, 0);
lean_inc(v_toFun_70_);
lean_dec_ref(v___x_69_);
v___x_71_ = lean_apply_1(v_toFun_70_, v_i_67_);
v_fst_72_ = lean_ctor_get(v___x_71_, 0);
lean_inc(v_fst_72_);
v_snd_73_ = lean_ctor_get(v___x_71_, 1);
lean_inc(v_snd_73_);
lean_dec_ref(v___x_71_);
v___x_74_ = lean_nat_dec_lt(v_snd_73_, v_D_64_);
if (v___x_74_ == 0)
{
lean_object* v___x_75_; 
lean_dec(v_snd_73_);
lean_dec(v_fst_72_);
lean_dec(v_f_66_);
v___x_75_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_75_;
}
else
{
lean_object* v___x_76_; 
v___x_76_ = lean_apply_2(v_f_66_, v_fst_72_, v_snd_73_);
return v___x_76_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg___boxed(lean_object* v_D_77_, lean_object* v_d_78_, lean_object* v_f_79_, lean_object* v_i_80_){
_start:
{
lean_object* v_res_81_; 
v_res_81_ = lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg(v_D_77_, v_d_78_, v_f_79_, v_i_80_);
lean_dec(v_D_77_);
return v_res_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn(lean_object* v_D_82_, lean_object* v_m_83_, lean_object* v_d_84_, lean_object* v_f_85_, lean_object* v_i_86_){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lp_TensorEngine_TensorEngine_Blocks_flatIn___redArg(v_D_82_, v_d_84_, v_f_85_, v_i_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_flatIn___boxed(lean_object* v_D_88_, lean_object* v_m_89_, lean_object* v_d_90_, lean_object* v_f_91_, lean_object* v_i_92_){
_start:
{
lean_object* v_res_93_; 
v_res_93_ = lp_TensorEngine_TensorEngine_Blocks_flatIn(v_D_88_, v_m_89_, v_d_90_, v_f_91_, v_i_92_);
lean_dec(v_m_89_);
lean_dec(v_D_88_);
return v_res_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut___redArg(lean_object* v_d_94_, lean_object* v_v_95_, lean_object* v_j_96_, lean_object* v_a_97_){
_start:
{
uint8_t v___x_98_; 
v___x_98_ = lean_nat_dec_lt(v_a_97_, v_d_94_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; 
lean_dec(v_a_97_);
lean_dec(v_j_96_);
lean_dec(v_v_95_);
lean_dec(v_d_94_);
v___x_99_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_99_;
}
else
{
lean_object* v___x_100_; lean_object* v_toFun_101_; lean_object* v___x_103_; uint8_t v_isShared_104_; uint8_t v_isSharedCheck_110_; 
v___x_100_ = lp_mathlib_finProdFinEquiv___redArg(v_d_94_);
v_toFun_101_ = lean_ctor_get(v___x_100_, 0);
v_isSharedCheck_110_ = !lean_is_exclusive(v___x_100_);
if (v_isSharedCheck_110_ == 0)
{
lean_object* v_unused_111_; 
v_unused_111_ = lean_ctor_get(v___x_100_, 1);
lean_dec(v_unused_111_);
v___x_103_ = v___x_100_;
v_isShared_104_ = v_isSharedCheck_110_;
goto v_resetjp_102_;
}
else
{
lean_inc(v_toFun_101_);
lean_dec(v___x_100_);
v___x_103_ = lean_box(0);
v_isShared_104_ = v_isSharedCheck_110_;
goto v_resetjp_102_;
}
v_resetjp_102_:
{
lean_object* v___x_106_; 
if (v_isShared_104_ == 0)
{
lean_ctor_set(v___x_103_, 1, v_a_97_);
lean_ctor_set(v___x_103_, 0, v_j_96_);
v___x_106_ = v___x_103_;
goto v_reusejp_105_;
}
else
{
lean_object* v_reuseFailAlloc_109_; 
v_reuseFailAlloc_109_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_109_, 0, v_j_96_);
lean_ctor_set(v_reuseFailAlloc_109_, 1, v_a_97_);
v___x_106_ = v_reuseFailAlloc_109_;
goto v_reusejp_105_;
}
v_reusejp_105_:
{
lean_object* v___x_107_; lean_object* v___x_108_; 
v___x_107_ = lean_apply_1(v_toFun_101_, v___x_106_);
v___x_108_ = lean_apply_1(v_v_95_, v___x_107_);
return v___x_108_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut(lean_object* v_D_112_, lean_object* v_m_113_, lean_object* v_d_114_, lean_object* v_v_115_, lean_object* v_j_116_, lean_object* v_a_117_){
_start:
{
lean_object* v___x_118_; 
v___x_118_ = lp_TensorEngine_TensorEngine_Blocks_readOut___redArg(v_d_114_, v_v_115_, v_j_116_, v_a_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_readOut___boxed(lean_object* v_D_119_, lean_object* v_m_120_, lean_object* v_d_121_, lean_object* v_v_122_, lean_object* v_j_123_, lean_object* v_a_124_){
_start:
{
lean_object* v_res_125_; 
v_res_125_ = lp_TensorEngine_TensorEngine_Blocks_readOut(v_D_119_, v_m_120_, v_d_121_, v_v_122_, v_j_123_, v_a_124_);
lean_dec(v_m_120_);
lean_dec(v_D_119_);
return v_res_125_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
