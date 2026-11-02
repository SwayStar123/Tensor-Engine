// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.LinProg
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Degenerate.Frozen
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
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_instAddCommMonoid;
lean_object* lp_mathlib_Finset_sum___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Pi_single___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0(lean_object* v_N_1_, lean_object* v_c_2_, lean_object* v_k_3_, lean_object* v_u_4_, lean_object* v_a_5_){
_start:
{
lean_object* v_idx_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; 
v_idx_6_ = lean_ctor_get(v_N_1_, 0);
lean_inc_ref(v_idx_6_);
lean_dec_ref(v_N_1_);
lean_inc(v_a_5_);
v___x_7_ = lean_apply_1(v_c_2_, v_a_5_);
v___x_8_ = lean_apply_1(v_idx_6_, v_a_5_);
v___x_9_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_3_, v_u_4_, v___x_8_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v___x_7_);
lean_closure_set(v___f_10_, 1, v___x_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0___boxed(lean_object* v_N_11_, lean_object* v_c_12_, lean_object* v_k_13_, lean_object* v_u_14_, lean_object* v_a_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0(v_N_11_, v_c_12_, v_k_13_, v_u_14_, v_a_15_);
lean_dec(v_k_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg(lean_object* v_inst_17_, lean_object* v_N_18_, lean_object* v_k_19_, lean_object* v_c_20_, lean_object* v_u_21_){
_start:
{
lean_object* v___f_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_22_, 0, v_N_18_);
lean_closure_set(v___f_22_, 1, v_c_20_);
lean_closure_set(v___f_22_, 2, v_k_19_);
lean_closure_set(v___f_22_, 3, v_u_21_);
v___x_23_ = lp_mathlib_Real_instAddCommMonoid;
v___x_24_ = lp_mathlib_Finset_sum___redArg(v___x_23_, v_inst_17_, v___f_22_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_lev(lean_object* v_Tag_25_, lean_object* v_inst_26_, lean_object* v_N_27_, lean_object* v_k_28_, lean_object* v_c_29_, lean_object* v_u_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_lev___redArg(v_inst_26_, v_N_27_, v_k_28_, v_c_29_, v_u_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0(lean_object* v___x_32_, lean_object* v_i_33_){
_start:
{
lean_inc(v___x_32_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0___boxed(lean_object* v___x_34_, lean_object* v_i_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0(v___x_34_, v_i_35_);
lean_dec(v_i_35_);
lean_dec(v___x_34_);
return v_res_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0(void){
_start:
{
lean_object* v___x_37_; lean_object* v___f_38_; 
v___x_37_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_38_, 0, v___x_37_);
return v___f_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg(lean_object* v_inst_39_, lean_object* v_a_40_, lean_object* v_j_41_){
_start:
{
lean_object* v___f_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___f_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg___closed__0);
v___x_43_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_44_ = lp_mathlib_Pi_single___redArg(v___f_42_, v_inst_39_, v_a_40_, v___x_43_, v_j_41_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bs(lean_object* v_Tag_45_, lean_object* v_inst_46_, lean_object* v_a_47_, lean_object* v_j_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bs___redArg(v_inst_46_, v_a_47_, v_j_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg(lean_object* v_N_50_, lean_object* v_k_51_, lean_object* v_m_52_, lean_object* v_a_53_){
_start:
{
lean_object* v_idx_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v_idx_54_ = lean_ctor_get(v_N_50_, 0);
lean_inc_ref(v_idx_54_);
lean_dec_ref(v_N_50_);
v___x_55_ = lean_apply_1(v_idx_54_, v_a_53_);
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_51_, v_m_52_, v___x_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg___boxed(lean_object* v_N_57_, lean_object* v_k_58_, lean_object* v_m_59_, lean_object* v_a_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg(v_N_57_, v_k_58_, v_m_59_, v_a_60_);
lean_dec(v_k_58_);
return v_res_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt(lean_object* v_Tag_62_, lean_object* v_inst_63_, lean_object* v_N_64_, lean_object* v_k_65_, lean_object* v_m_66_, lean_object* v_a_67_){
_start:
{
lean_object* v___x_68_; 
v___x_68_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___redArg(v_N_64_, v_k_65_, v_m_66_, v_a_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_mt___boxed(lean_object* v_Tag_69_, lean_object* v_inst_70_, lean_object* v_N_71_, lean_object* v_k_72_, lean_object* v_m_73_, lean_object* v_a_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_mt(v_Tag_69_, v_inst_70_, v_N_71_, v_k_72_, v_m_73_, v_a_74_);
lean_dec(v_k_72_);
lean_dec(v_inst_70_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___redArg(lean_object* v_inst_76_, lean_object* v_W_77_){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_78_ = l_List_lengthTR___redArg(v_inst_76_);
v___x_79_ = lean_nat_add(v_W_77_, v___x_78_);
lean_dec(v___x_78_);
v___x_80_ = lean_unsigned_to_nat(1u);
v___x_81_ = lean_nat_add(v___x_79_, v___x_80_);
lean_dec(v___x_79_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___redArg___boxed(lean_object* v_inst_82_, lean_object* v_W_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___redArg(v_inst_82_, v_W_83_);
lean_dec(v_W_83_);
lean_dec(v_inst_82_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat(lean_object* v_Tag_85_, lean_object* v_inst_86_, lean_object* v_N_87_, lean_object* v_W_88_){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_89_ = l_List_lengthTR___redArg(v_inst_86_);
v___x_90_ = lean_nat_add(v_W_88_, v___x_89_);
lean_dec(v___x_89_);
v___x_91_ = lean_unsigned_to_nat(1u);
v___x_92_ = lean_nat_add(v___x_90_, v___x_91_);
lean_dec(v___x_90_);
return v___x_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat___boxed(lean_object* v_Tag_93_, lean_object* v_inst_94_, lean_object* v_N_95_, lean_object* v_W_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_nMat(v_Tag_93_, v_inst_94_, v_N_95_, v_W_96_);
lean_dec(v_W_96_);
lean_dec_ref(v_N_95_);
lean_dec(v_inst_94_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg(lean_object* v_inst_98_, lean_object* v_W_99_, lean_object* v_k_100_){
_start:
{
lean_object* v___x_101_; uint8_t v___x_102_; 
v___x_101_ = l_List_lengthTR___redArg(v_inst_98_);
v___x_102_ = lean_nat_dec_le(v_k_100_, v___x_101_);
if (v___x_102_ == 0)
{
lean_object* v___x_103_; 
v___x_103_ = lean_nat_add(v_W_99_, v___x_101_);
lean_dec(v___x_101_);
return v___x_103_;
}
else
{
lean_object* v___x_104_; 
lean_dec(v___x_101_);
v___x_104_ = lean_nat_add(v_W_99_, v_k_100_);
return v___x_104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg___boxed(lean_object* v_inst_105_, lean_object* v_W_106_, lean_object* v_k_107_){
_start:
{
lean_object* v_res_108_; 
v_res_108_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg(v_inst_105_, v_W_106_, v_k_107_);
lean_dec(v_k_107_);
lean_dec(v_W_106_);
lean_dec(v_inst_105_);
return v_res_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat(lean_object* v_Tag_109_, lean_object* v_inst_110_, lean_object* v_N_111_, lean_object* v_W_112_, lean_object* v_k_113_){
_start:
{
lean_object* v___x_114_; 
v___x_114_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___redArg(v_inst_110_, v_W_112_, v_k_113_);
return v___x_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat___boxed(lean_object* v_Tag_115_, lean_object* v_inst_116_, lean_object* v_N_117_, lean_object* v_W_118_, lean_object* v_k_119_){
_start:
{
lean_object* v_res_120_; 
v_res_120_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_freshMat(v_Tag_115_, v_inst_116_, v_N_117_, v_W_118_, v_k_119_);
lean_dec(v_k_119_);
lean_dec(v_W_118_);
lean_dec_ref(v_N_117_);
lean_dec(v_inst_116_);
return v_res_120_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___redArg(lean_object* v_inst_121_){
_start:
{
lean_object* v___x_122_; 
v___x_122_ = l_List_lengthTR___redArg(v_inst_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___redArg___boxed(lean_object* v_inst_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___redArg(v_inst_123_);
lean_dec(v_inst_123_);
return v_res_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns(lean_object* v_Tag_125_, lean_object* v_inst_126_, lean_object* v___N_127_){
_start:
{
lean_object* v___x_128_; 
v___x_128_ = l_List_lengthTR___redArg(v_inst_126_);
return v___x_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns___boxed(lean_object* v_Tag_129_, lean_object* v_inst_130_, lean_object* v___N_131_){
_start:
{
lean_object* v_res_132_; 
v_res_132_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_nIns(v_Tag_129_, v_inst_130_, v___N_131_);
lean_dec_ref(v___N_131_);
lean_dec(v_inst_130_);
return v_res_132_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_LinProg(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
