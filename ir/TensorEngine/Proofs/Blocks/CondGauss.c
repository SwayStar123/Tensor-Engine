// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.CondGauss
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.GaussRows public import TensorEngine.Proofs.Blocks.RandStream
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idG(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idG___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK___redArg(lean_object* v_inst_1_, lean_object* v_K_2_, lean_object* v_x_3_, lean_object* v_y_4_){
_start:
{
lean_object* v_fst_5_; lean_object* v_snd_6_; lean_object* v_fst_7_; lean_object* v_snd_8_; lean_object* v___x_9_; uint8_t v___x_10_; 
v_fst_5_ = lean_ctor_get(v_x_3_, 0);
lean_inc(v_fst_5_);
v_snd_6_ = lean_ctor_get(v_x_3_, 1);
lean_inc(v_snd_6_);
lean_dec_ref(v_x_3_);
v_fst_7_ = lean_ctor_get(v_y_4_, 0);
lean_inc(v_fst_7_);
v_snd_8_ = lean_ctor_get(v_y_4_, 1);
lean_inc(v_snd_8_);
lean_dec_ref(v_y_4_);
v___x_9_ = lean_apply_2(v_inst_1_, v_fst_5_, v_fst_7_);
v___x_10_ = lean_unbox(v___x_9_);
if (v___x_10_ == 0)
{
lean_object* v___x_11_; 
lean_dec(v_snd_8_);
lean_dec(v_snd_6_);
lean_dec(v_K_2_);
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_11_;
}
else
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_2(v_K_2_, v_snd_6_, v_snd_8_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK(lean_object* v_00_u03b9_13_, lean_object* v_inst_14_, lean_object* v_S_15_, lean_object* v_K_16_, lean_object* v_x_17_, lean_object* v_y_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Blocks_kronK___redArg(v_inst_14_, v_K_16_, v_x_17_, v_y_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kronK___boxed(lean_object* v_00_u03b9_20_, lean_object* v_inst_21_, lean_object* v_S_22_, lean_object* v_K_23_, lean_object* v_x_24_, lean_object* v_y_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Blocks_kronK(v_00_u03b9_20_, v_inst_21_, v_S_22_, v_K_23_, v_x_24_, v_y_25_);
lean_dec(v_S_22_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___redArg(lean_object* v_d_27_, lean_object* v_X_28_, lean_object* v_c_29_, lean_object* v_i_30_){
_start:
{
uint8_t v___x_31_; 
v___x_31_ = lean_nat_dec_lt(v_c_29_, v_d_27_);
if (v___x_31_ == 0)
{
lean_object* v___x_32_; 
lean_dec(v_i_30_);
lean_dec(v_c_29_);
lean_dec(v_X_28_);
v___x_32_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_32_;
}
else
{
lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_33_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_33_, 0, v_c_29_);
lean_ctor_set(v___x_33_, 1, v_i_30_);
v___x_34_ = lean_apply_1(v_X_28_, v___x_33_);
return v___x_34_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___redArg___boxed(lean_object* v_d_35_, lean_object* v_X_36_, lean_object* v_c_37_, lean_object* v_i_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Blocks_xFam___redArg(v_d_35_, v_X_36_, v_c_37_, v_i_38_);
lean_dec(v_d_35_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam(lean_object* v_d_40_, lean_object* v_n_41_, lean_object* v_X_42_, lean_object* v_c_43_, lean_object* v_i_44_){
_start:
{
lean_object* v___x_45_; 
v___x_45_ = lp_TensorEngine_TensorEngine_Blocks_xFam___redArg(v_d_40_, v_X_42_, v_c_43_, v_i_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xFam___boxed(lean_object* v_d_46_, lean_object* v_n_47_, lean_object* v_X_48_, lean_object* v_c_49_, lean_object* v_i_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Blocks_xFam(v_d_46_, v_n_47_, v_X_48_, v_c_49_, v_i_50_);
lean_dec(v_n_47_);
lean_dec(v_d_46_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix___redArg___lam__0(lean_object* v_rc_52_, lean_object* v_L_53_, lean_object* v_00_u03b6_54_, lean_object* v_s_55_){
_start:
{
lean_object* v_fst_56_; lean_object* v_snd_57_; lean_object* v___x_59_; uint8_t v_isShared_60_; uint8_t v_isSharedCheck_67_; 
v_fst_56_ = lean_ctor_get(v_rc_52_, 0);
v_snd_57_ = lean_ctor_get(v_rc_52_, 1);
v_isSharedCheck_67_ = !lean_is_exclusive(v_rc_52_);
if (v_isSharedCheck_67_ == 0)
{
v___x_59_ = v_rc_52_;
v_isShared_60_ = v_isSharedCheck_67_;
goto v_resetjp_58_;
}
else
{
lean_inc(v_snd_57_);
lean_inc(v_fst_56_);
lean_dec(v_rc_52_);
v___x_59_ = lean_box(0);
v_isShared_60_ = v_isSharedCheck_67_;
goto v_resetjp_58_;
}
v_resetjp_58_:
{
lean_object* v___x_61_; lean_object* v___x_63_; 
lean_inc(v_s_55_);
v___x_61_ = lean_apply_2(v_L_53_, v_snd_57_, v_s_55_);
if (v_isShared_60_ == 0)
{
lean_ctor_set(v___x_59_, 1, v_s_55_);
v___x_63_ = v___x_59_;
goto v_reusejp_62_;
}
else
{
lean_object* v_reuseFailAlloc_66_; 
v_reuseFailAlloc_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_66_, 0, v_fst_56_);
lean_ctor_set(v_reuseFailAlloc_66_, 1, v_s_55_);
v___x_63_ = v_reuseFailAlloc_66_;
goto v_reusejp_62_;
}
v_reusejp_62_:
{
lean_object* v___x_64_; lean_object* v___f_65_; 
v___x_64_ = lean_apply_1(v_00_u03b6_54_, v___x_63_);
v___f_65_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_65_, 0, v___x_61_);
lean_closure_set(v___f_65_, 1, v___x_64_);
return v___f_65_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix___redArg(lean_object* v_d_68_, lean_object* v_L_69_, lean_object* v_00_u03b6_70_, lean_object* v_rc_71_){
_start:
{
lean_object* v___f_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___f_72_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_lmix___redArg___lam__0), 4, 3);
lean_closure_set(v___f_72_, 0, v_rc_71_);
lean_closure_set(v___f_72_, 1, v_L_69_);
lean_closure_set(v___f_72_, 2, v_00_u03b6_70_);
v___x_73_ = l_List_finRange(v_d_68_);
v___x_74_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_73_, v___f_72_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lmix(lean_object* v_00_u03b9_75_, lean_object* v_d_76_, lean_object* v_L_77_, lean_object* v_00_u03b6_78_, lean_object* v_rc_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Blocks_lmix___redArg(v_d_76_, v_L_77_, v_00_u03b6_78_, v_rc_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat___redArg(lean_object* v_inst_81_, lean_object* v_f_82_, lean_object* v_rc_83_, lean_object* v_rk_84_){
_start:
{
lean_object* v_fst_85_; lean_object* v_snd_86_; lean_object* v_fst_87_; lean_object* v_snd_88_; lean_object* v___x_89_; uint8_t v___x_90_; 
v_fst_85_ = lean_ctor_get(v_rc_83_, 0);
lean_inc(v_fst_85_);
v_snd_86_ = lean_ctor_get(v_rc_83_, 1);
lean_inc(v_snd_86_);
lean_dec_ref(v_rc_83_);
v_fst_87_ = lean_ctor_get(v_rk_84_, 0);
lean_inc(v_fst_87_);
v_snd_88_ = lean_ctor_get(v_rk_84_, 1);
lean_inc(v_snd_88_);
lean_dec_ref(v_rk_84_);
v___x_89_ = lean_apply_2(v_inst_81_, v_fst_85_, v_fst_87_);
v___x_90_ = lean_unbox(v___x_89_);
if (v___x_90_ == 0)
{
lean_object* v___x_91_; 
lean_dec(v_snd_88_);
lean_dec(v_snd_86_);
lean_dec(v_f_82_);
v___x_91_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_91_;
}
else
{
lean_object* v___x_92_; 
v___x_92_ = lean_apply_2(v_f_82_, v_snd_86_, v_snd_88_);
return v___x_92_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat(lean_object* v_00_u03b9_93_, lean_object* v_inst_94_, lean_object* v_d_95_, lean_object* v_00_u03ba_96_, lean_object* v_f_97_, lean_object* v_rc_98_, lean_object* v_rk_99_){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Blocks_bdMat___redArg(v_inst_94_, v_f_97_, v_rc_98_, v_rk_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_bdMat___boxed(lean_object* v_00_u03b9_101_, lean_object* v_inst_102_, lean_object* v_d_103_, lean_object* v_00_u03ba_104_, lean_object* v_f_105_, lean_object* v_rc_106_, lean_object* v_rk_107_){
_start:
{
lean_object* v_res_108_; 
v_res_108_ = lp_TensorEngine_TensorEngine_Blocks_bdMat(v_00_u03b9_101_, v_inst_102_, v_d_103_, v_00_u03ba_104_, v_f_105_, v_rc_106_, v_rk_107_);
lean_dec(v_d_103_);
return v_res_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idG(lean_object* v_d_109_, lean_object* v_a_110_, lean_object* v_b_111_){
_start:
{
uint8_t v___x_112_; 
v___x_112_ = lean_nat_dec_eq(v_a_110_, v_b_111_);
if (v___x_112_ == 0)
{
lean_object* v___x_113_; 
v___x_113_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_113_;
}
else
{
uint8_t v___x_114_; 
v___x_114_ = lean_nat_dec_lt(v_a_110_, v_d_109_);
if (v___x_114_ == 0)
{
lean_object* v___x_115_; 
v___x_115_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_115_;
}
else
{
lean_object* v___x_116_; 
v___x_116_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_116_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idG___boxed(lean_object* v_d_117_, lean_object* v_a_118_, lean_object* v_b_119_){
_start:
{
lean_object* v_res_120_; 
v_res_120_ = lp_TensorEngine_TensorEngine_Blocks_idG(v_d_117_, v_a_118_, v_b_119_);
lean_dec(v_b_119_);
lean_dec(v_a_118_);
lean_dec(v_d_117_);
return v_res_120_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GaussRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandStream(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_CondGauss(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_GaussRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandStream(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
