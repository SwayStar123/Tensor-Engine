// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Embed
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Defs public import TensorEngine.Proofs.Programs.General.X.MlpNet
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eMat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eMat___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eTr(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eTr___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rd(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rd___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c6___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c8___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(lean_object* v_D_1_, lean_object* v_e_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v_toFun_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
lean_inc(v_D_1_);
v___x_3_ = lp_mathlib_finProdFinEquiv___redArg(v_D_1_);
v___x_4_ = lp_mathlib_Equiv_symm___redArg(v___x_3_);
v_toFun_5_ = lean_ctor_get(v___x_4_, 0);
lean_inc(v_toFun_5_);
lean_dec_ref(v___x_4_);
v___x_6_ = lean_nat_mul(v_D_1_, v_D_1_);
lean_dec(v_D_1_);
v___x_7_ = lean_nat_mod(v_e_2_, v___x_6_);
lean_dec(v___x_6_);
v___x_8_ = lean_apply_1(v_toFun_5_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg___boxed(lean_object* v_D_9_, lean_object* v_e_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_9_, v_e_10_);
lean_dec(v_e_10_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub(lean_object* v_D_12_, lean_object* v_S_13_, lean_object* v_e_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_12_, v_e_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_sub___boxed(lean_object* v_D_16_, lean_object* v_S_17_, lean_object* v_e_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub(v_D_16_, v_S_17_, v_e_18_);
lean_dec(v_e_18_);
lean_dec_ref(v_S_17_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eMat(lean_object* v_D_20_, lean_object* v_S_21_, lean_object* v_e_22_){
_start:
{
lean_object* v_mat_23_; lean_object* v_tr_24_; lean_object* v_lab_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___y_31_; uint8_t v___x_39_; 
v_mat_23_ = lean_ctor_get(v_S_21_, 3);
lean_inc_ref(v_mat_23_);
v_tr_24_ = lean_ctor_get(v_S_21_, 4);
lean_inc_ref(v_tr_24_);
v_lab_25_ = lean_ctor_get(v_S_21_, 9);
lean_inc_ref(v_lab_25_);
lean_dec_ref(v_S_21_);
v___x_26_ = lean_nat_mul(v_D_20_, v_D_20_);
v___x_27_ = lean_nat_div(v_e_22_, v___x_26_);
lean_dec(v___x_26_);
lean_inc(v___x_27_);
v___x_28_ = lean_apply_1(v_mat_23_, v___x_27_);
v___x_29_ = lean_apply_1(v_tr_24_, v___x_27_);
v___x_39_ = lean_unbox(v___x_29_);
if (v___x_39_ == 0)
{
lean_object* v___x_40_; lean_object* v_fst_41_; 
lean_inc(v_D_20_);
v___x_40_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_20_, v_e_22_);
v_fst_41_ = lean_ctor_get(v___x_40_, 0);
lean_inc(v_fst_41_);
lean_dec_ref(v___x_40_);
v___y_31_ = v_fst_41_;
goto v___jp_30_;
}
else
{
lean_object* v___x_42_; lean_object* v_snd_43_; 
lean_inc(v_D_20_);
v___x_42_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_20_, v_e_22_);
v_snd_43_ = lean_ctor_get(v___x_42_, 1);
lean_inc(v_snd_43_);
lean_dec_ref(v___x_42_);
v___y_31_ = v_snd_43_;
goto v___jp_30_;
}
v___jp_30_:
{
uint8_t v___x_32_; 
v___x_32_ = lean_unbox(v___x_29_);
if (v___x_32_ == 0)
{
lean_object* v___x_33_; lean_object* v_snd_34_; lean_object* v___x_35_; 
v___x_33_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_20_, v_e_22_);
v_snd_34_ = lean_ctor_get(v___x_33_, 1);
lean_inc(v_snd_34_);
lean_dec_ref(v___x_33_);
v___x_35_ = lean_apply_3(v_lab_25_, v___x_28_, v___y_31_, v_snd_34_);
return v___x_35_;
}
else
{
lean_object* v___x_36_; lean_object* v_fst_37_; lean_object* v___x_38_; 
v___x_36_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_20_, v_e_22_);
v_fst_37_ = lean_ctor_get(v___x_36_, 0);
lean_inc(v_fst_37_);
lean_dec_ref(v___x_36_);
v___x_38_ = lean_apply_3(v_lab_25_, v___x_28_, v___y_31_, v_fst_37_);
return v___x_38_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eMat___boxed(lean_object* v_D_44_, lean_object* v_S_45_, lean_object* v_e_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Blocks_eMat(v_D_44_, v_S_45_, v_e_46_);
lean_dec(v_e_46_);
return v_res_47_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eTr(lean_object* v_D_48_, lean_object* v_S_49_, lean_object* v_e_50_){
_start:
{
lean_object* v_tr_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; uint8_t v___x_55_; 
v_tr_51_ = lean_ctor_get(v_S_49_, 4);
lean_inc_ref(v_tr_51_);
lean_dec_ref(v_S_49_);
v___x_52_ = lean_nat_mul(v_D_48_, v_D_48_);
v___x_53_ = lean_nat_div(v_e_50_, v___x_52_);
lean_dec(v___x_52_);
v___x_54_ = lean_apply_1(v_tr_51_, v___x_53_);
v___x_55_ = lean_unbox(v___x_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eTr___boxed(lean_object* v_D_56_, lean_object* v_S_57_, lean_object* v_e_58_){
_start:
{
uint8_t v_res_59_; lean_object* v_r_60_; 
v_res_59_ = lp_TensorEngine_TensorEngine_Blocks_eTr(v_D_56_, v_S_57_, v_e_58_);
lean_dec(v_e_58_);
lean_dec(v_D_56_);
v_r_60_ = lean_box(v_res_59_);
return v_r_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rd(lean_object* v_N_61_, lean_object* v_u_62_, lean_object* v_e_63_){
_start:
{
uint8_t v___x_64_; 
v___x_64_ = lean_nat_dec_lt(v_e_63_, v_N_61_);
if (v___x_64_ == 0)
{
lean_object* v___x_65_; 
lean_dec(v_e_63_);
lean_dec(v_u_62_);
v___x_65_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_65_;
}
else
{
lean_object* v___x_66_; 
v___x_66_ = lean_apply_1(v_u_62_, v_e_63_);
return v___x_66_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rd___boxed(lean_object* v_N_67_, lean_object* v_u_68_, lean_object* v_e_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Blocks_rd(v_N_67_, v_u_68_, v_e_69_);
lean_dec(v_N_67_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0(lean_object* v_D_71_, lean_object* v_t_72_, lean_object* v_a_73_, lean_object* v_N_74_, lean_object* v_u_75_, lean_object* v_b_76_){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_77_ = lean_nat_mul(v_D_71_, v_D_71_);
v___x_78_ = lean_nat_mul(v_t_72_, v___x_77_);
lean_dec(v___x_77_);
v___x_79_ = lean_nat_mul(v_D_71_, v_a_73_);
v___x_80_ = lean_nat_add(v_b_76_, v___x_79_);
lean_dec(v___x_79_);
v___x_81_ = lean_nat_add(v___x_78_, v___x_80_);
lean_dec(v___x_80_);
lean_dec(v___x_78_);
v___x_82_ = lp_TensorEngine_TensorEngine_Blocks_rd(v_N_74_, v_u_75_, v___x_81_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0___boxed(lean_object* v_D_83_, lean_object* v_t_84_, lean_object* v_a_85_, lean_object* v_N_86_, lean_object* v_u_87_, lean_object* v_b_88_){
_start:
{
lean_object* v_res_89_; 
v_res_89_ = lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0(v_D_83_, v_t_84_, v_a_85_, v_N_86_, v_u_87_, v_b_88_);
lean_dec(v_b_88_);
lean_dec(v_N_86_);
lean_dec(v_a_85_);
lean_dec(v_t_84_);
lean_dec(v_D_83_);
return v_res_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmRow(lean_object* v_D_90_, lean_object* v_N_91_, lean_object* v_u_92_, lean_object* v_t_93_, lean_object* v_a_94_){
_start:
{
lean_object* v___f_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
lean_inc(v_D_90_);
v___f_95_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmRow___lam__0___boxed), 6, 5);
lean_closure_set(v___f_95_, 0, v_D_90_);
lean_closure_set(v___f_95_, 1, v_t_93_);
lean_closure_set(v___f_95_, 2, v_a_94_);
lean_closure_set(v___f_95_, 3, v_N_91_);
lean_closure_set(v___f_95_, 4, v_u_92_);
v___x_96_ = l_List_finRange(v_D_90_);
v___x_97_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_96_, v___f_95_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___redArg(lean_object* v_D_98_, lean_object* v_N_99_, lean_object* v_m_x27_100_, lean_object* v_t_101_){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_102_ = lean_nat_mul(v_D_98_, v_D_98_);
v___x_103_ = lean_nat_mul(v_t_101_, v___x_102_);
lean_dec(v___x_102_);
v___x_104_ = lp_TensorEngine_TensorEngine_Blocks_rd(v_N_99_, v_m_x27_100_, v___x_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___redArg___boxed(lean_object* v_D_105_, lean_object* v_N_106_, lean_object* v_m_x27_107_, lean_object* v_t_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine_TensorEngine_Blocks_mrect___redArg(v_D_105_, v_N_106_, v_m_x27_107_, v_t_108_);
lean_dec(v_t_108_);
lean_dec(v_N_106_);
lean_dec(v_D_105_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect(lean_object* v_D_110_, lean_object* v_N_111_, lean_object* v_m_x27_112_, lean_object* v_k_113_, lean_object* v_t_114_){
_start:
{
lean_object* v___x_115_; 
v___x_115_ = lp_TensorEngine_TensorEngine_Blocks_mrect___redArg(v_D_110_, v_N_111_, v_m_x27_112_, v_t_114_);
return v___x_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mrect___boxed(lean_object* v_D_116_, lean_object* v_N_117_, lean_object* v_m_x27_118_, lean_object* v_k_119_, lean_object* v_t_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Blocks_mrect(v_D_116_, v_N_117_, v_m_x27_118_, v_k_119_, v_t_120_);
lean_dec(v_t_120_);
lean_dec(v_k_119_);
lean_dec(v_N_117_);
lean_dec(v_D_116_);
return v_res_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c6___lam__0(lean_object* v_D_122_, lean_object* v_e_123_, lean_object* v_u_x27_124_, lean_object* v_t_125_, lean_object* v___y_126_){
_start:
{
lean_object* v___x_127_; 
v___x_127_ = lp_TensorEngine_TensorEngine_Blocks_asmRow(v_D_122_, v_e_123_, v_u_x27_124_, v_t_125_, v___y_126_);
return v___x_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c6(lean_object* v_D_128_, lean_object* v_S_129_, lean_object* v_e_130_, lean_object* v_m_x27_131_, lean_object* v_u_x27_132_){
_start:
{
lean_object* v___x_133_; lean_object* v_fst_134_; lean_object* v_snd_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; uint8_t v___x_139_; 
lean_inc(v_D_128_);
v___x_133_ = lp_TensorEngine_TensorEngine_Blocks_Spec_sub___redArg(v_D_128_, v_e_130_);
v_fst_134_ = lean_ctor_get(v___x_133_, 0);
lean_inc(v_fst_134_);
v_snd_135_ = lean_ctor_get(v___x_133_, 1);
lean_inc(v_snd_135_);
lean_dec_ref(v___x_133_);
v___x_136_ = lean_nat_mul(v_D_128_, v_D_128_);
v___x_137_ = lean_nat_div(v_e_130_, v___x_136_);
lean_dec(v___x_136_);
lean_inc(v___x_137_);
lean_inc_ref(v_S_129_);
v___x_138_ = lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(v_S_129_, v___x_137_);
v___x_139_ = lean_nat_dec_lt(v_fst_134_, v___x_138_);
lean_dec(v___x_138_);
lean_dec(v_fst_134_);
if (v___x_139_ == 0)
{
lean_object* v___x_140_; 
lean_dec(v___x_137_);
lean_dec(v_snd_135_);
lean_dec(v_u_x27_132_);
lean_dec(v_m_x27_131_);
lean_dec(v_e_130_);
lean_dec_ref(v_S_129_);
lean_dec(v_D_128_);
v___x_140_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_140_;
}
else
{
lean_object* v___x_141_; uint8_t v___x_142_; 
lean_inc(v___x_137_);
lean_inc_ref(v_S_129_);
v___x_141_ = lp_TensorEngine_TensorEngine_Blocks_Spec_inD___redArg(v_S_129_, v___x_137_);
v___x_142_ = lean_nat_dec_lt(v_snd_135_, v___x_141_);
lean_dec(v___x_141_);
if (v___x_142_ == 0)
{
lean_object* v___x_143_; 
lean_dec(v___x_137_);
lean_dec(v_snd_135_);
lean_dec(v_u_x27_132_);
lean_dec(v_m_x27_131_);
lean_dec(v_e_130_);
lean_dec_ref(v_S_129_);
lean_dec(v_D_128_);
v___x_143_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_143_;
}
else
{
lean_object* v_00_u03a6_144_; lean_object* v___f_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v_00_u03a6_144_ = lean_ctor_get(v_S_129_, 6);
lean_inc(v_00_u03a6_144_);
lean_dec_ref(v_S_129_);
lean_inc(v_e_130_);
lean_inc(v_D_128_);
v___f_145_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_e_u03c6___lam__0), 5, 3);
lean_closure_set(v___f_145_, 0, v_D_128_);
lean_closure_set(v___f_145_, 1, v_e_130_);
lean_closure_set(v___f_145_, 2, v_u_x27_132_);
lean_inc(v___x_137_);
v___x_146_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mrect___boxed), 5, 4);
lean_closure_set(v___x_146_, 0, v_D_128_);
lean_closure_set(v___x_146_, 1, v_e_130_);
lean_closure_set(v___x_146_, 2, v_m_x27_131_);
lean_closure_set(v___x_146_, 3, v___x_137_);
v___x_147_ = lean_apply_4(v_00_u03a6_144_, v___x_137_, v___x_146_, v___f_145_, v_snd_135_);
return v___x_147_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c8___lam__0(lean_object* v_D_148_, lean_object* v_b_149_, lean_object* v_u_x27_150_, lean_object* v_t_151_, lean_object* v___y_152_){
_start:
{
lean_object* v___x_153_; 
v___x_153_ = lp_TensorEngine_TensorEngine_Blocks_asmRow(v_D_148_, v_b_149_, v_u_x27_150_, v_t_151_, v___y_152_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_e_u03c8(lean_object* v_D_154_, lean_object* v_S_155_, lean_object* v_b_156_, lean_object* v_m_x27_157_, lean_object* v_u_x27_158_){
_start:
{
lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; uint8_t v___x_162_; 
v___x_159_ = lean_nat_mul(v_D_154_, v_D_154_);
v___x_160_ = lean_nat_mod(v_b_156_, v___x_159_);
v___x_161_ = lean_unsigned_to_nat(0u);
v___x_162_ = lean_nat_dec_eq(v___x_160_, v___x_161_);
lean_dec(v___x_160_);
if (v___x_162_ == 0)
{
lean_object* v___x_163_; 
lean_dec(v___x_159_);
lean_dec(v_u_x27_158_);
lean_dec(v_m_x27_157_);
lean_dec(v_b_156_);
lean_dec_ref(v_S_155_);
lean_dec(v_D_154_);
v___x_163_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_163_;
}
else
{
lean_object* v_00_u03a8_164_; lean_object* v___f_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; 
v_00_u03a8_164_ = lean_ctor_get(v_S_155_, 7);
lean_inc(v_00_u03a8_164_);
lean_dec_ref(v_S_155_);
lean_inc(v_b_156_);
lean_inc(v_D_154_);
v___f_165_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_e_u03c8___lam__0), 5, 3);
lean_closure_set(v___f_165_, 0, v_D_154_);
lean_closure_set(v___f_165_, 1, v_b_156_);
lean_closure_set(v___f_165_, 2, v_u_x27_158_);
v___x_166_ = lean_nat_div(v_b_156_, v___x_159_);
lean_dec(v___x_159_);
lean_inc(v___x_166_);
v___x_167_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mrect___boxed), 5, 4);
lean_closure_set(v___x_167_, 0, v_D_154_);
lean_closure_set(v___x_167_, 1, v_b_156_);
lean_closure_set(v___x_167_, 2, v_m_x27_157_);
lean_closure_set(v___x_167_, 3, v___x_166_);
v___x_168_ = lean_apply_3(v_00_u03a8_164_, v___x_166_, v___x_167_, v___f_165_);
return v___x_168_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr___redArg(lean_object* v_D_169_, lean_object* v_N_170_, lean_object* v_G_171_, lean_object* v_j_172_, lean_object* v_t_173_, lean_object* v_a_174_){
_start:
{
lean_object* v___x_175_; lean_object* v___x_176_; 
v___x_175_ = lean_apply_1(v_G_171_, v_j_172_);
v___x_176_ = lp_TensorEngine_TensorEngine_Blocks_asmRow(v_D_169_, v_N_170_, v___x_175_, v_t_173_, v_a_174_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr(lean_object* v_D_177_, lean_object* v_m_178_, lean_object* v_N_179_, lean_object* v_G_180_, lean_object* v_k_181_, lean_object* v_j_182_, lean_object* v_t_183_, lean_object* v_a_184_){
_start:
{
lean_object* v___x_185_; 
v___x_185_ = lp_TensorEngine_TensorEngine_Blocks_asmArr___redArg(v_D_177_, v_N_179_, v_G_180_, v_j_182_, v_t_183_, v_a_184_);
return v___x_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmArr___boxed(lean_object* v_D_186_, lean_object* v_m_187_, lean_object* v_N_188_, lean_object* v_G_189_, lean_object* v_k_190_, lean_object* v_j_191_, lean_object* v_t_192_, lean_object* v_a_193_){
_start:
{
lean_object* v_res_194_; 
v_res_194_ = lp_TensorEngine_TensorEngine_Blocks_asmArr(v_D_186_, v_m_187_, v_N_188_, v_G_189_, v_k_190_, v_j_191_, v_t_192_, v_a_193_);
lean_dec(v_k_190_);
lean_dec(v_m_187_);
return v_res_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap___redArg(lean_object* v_S_195_, lean_object* v_x_196_){
_start:
{
lean_object* v_snd_197_; lean_object* v_dO_198_; lean_object* v_dI_199_; lean_object* v_lab_200_; lean_object* v_fst_201_; lean_object* v_fst_202_; lean_object* v_snd_203_; lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v_toFun_207_; lean_object* v___x_208_; lean_object* v_fst_209_; lean_object* v_snd_210_; lean_object* v___x_212_; uint8_t v_isShared_213_; uint8_t v_isSharedCheck_232_; 
v_snd_197_ = lean_ctor_get(v_x_196_, 1);
lean_inc(v_snd_197_);
v_dO_198_ = lean_ctor_get(v_S_195_, 1);
lean_inc_ref(v_dO_198_);
v_dI_199_ = lean_ctor_get(v_S_195_, 2);
lean_inc_ref(v_dI_199_);
v_lab_200_ = lean_ctor_get(v_S_195_, 9);
lean_inc_ref(v_lab_200_);
lean_dec_ref(v_S_195_);
v_fst_201_ = lean_ctor_get(v_x_196_, 0);
lean_inc_n(v_fst_201_, 2);
lean_dec_ref(v_x_196_);
v_fst_202_ = lean_ctor_get(v_snd_197_, 0);
lean_inc(v_fst_202_);
v_snd_203_ = lean_ctor_get(v_snd_197_, 1);
lean_inc(v_snd_203_);
lean_dec(v_snd_197_);
v___x_204_ = lean_apply_1(v_dO_198_, v_fst_201_);
v___x_205_ = lp_mathlib_finProdFinEquiv___redArg(v___x_204_);
v___x_206_ = lp_mathlib_Equiv_symm___redArg(v___x_205_);
v_toFun_207_ = lean_ctor_get(v___x_206_, 0);
lean_inc(v_toFun_207_);
lean_dec_ref(v___x_206_);
v___x_208_ = lean_apply_1(v_toFun_207_, v_fst_202_);
v_fst_209_ = lean_ctor_get(v___x_208_, 0);
v_snd_210_ = lean_ctor_get(v___x_208_, 1);
v_isSharedCheck_232_ = !lean_is_exclusive(v___x_208_);
if (v_isSharedCheck_232_ == 0)
{
v___x_212_ = v___x_208_;
v_isShared_213_ = v_isSharedCheck_232_;
goto v_resetjp_211_;
}
else
{
lean_inc(v_snd_210_);
lean_inc(v_fst_209_);
lean_dec(v___x_208_);
v___x_212_ = lean_box(0);
v_isShared_213_ = v_isSharedCheck_232_;
goto v_resetjp_211_;
}
v_resetjp_211_:
{
lean_object* v___x_214_; lean_object* v___x_215_; lean_object* v___x_216_; lean_object* v_toFun_217_; lean_object* v___x_218_; lean_object* v_fst_219_; lean_object* v_snd_220_; lean_object* v___x_222_; uint8_t v_isShared_223_; uint8_t v_isSharedCheck_231_; 
lean_inc(v_fst_201_);
v___x_214_ = lean_apply_1(v_dI_199_, v_fst_201_);
v___x_215_ = lp_mathlib_finProdFinEquiv___redArg(v___x_214_);
v___x_216_ = lp_mathlib_Equiv_symm___redArg(v___x_215_);
v_toFun_217_ = lean_ctor_get(v___x_216_, 0);
lean_inc(v_toFun_217_);
lean_dec_ref(v___x_216_);
v___x_218_ = lean_apply_1(v_toFun_217_, v_snd_203_);
v_fst_219_ = lean_ctor_get(v___x_218_, 0);
v_snd_220_ = lean_ctor_get(v___x_218_, 1);
v_isSharedCheck_231_ = !lean_is_exclusive(v___x_218_);
if (v_isSharedCheck_231_ == 0)
{
v___x_222_ = v___x_218_;
v_isShared_223_ = v_isSharedCheck_231_;
goto v_resetjp_221_;
}
else
{
lean_inc(v_snd_220_);
lean_inc(v_fst_219_);
lean_dec(v___x_218_);
v___x_222_ = lean_box(0);
v_isShared_223_ = v_isSharedCheck_231_;
goto v_resetjp_221_;
}
v_resetjp_221_:
{
lean_object* v___x_224_; lean_object* v___x_226_; 
v___x_224_ = lean_apply_3(v_lab_200_, v_fst_201_, v_snd_210_, v_snd_220_);
if (v_isShared_223_ == 0)
{
lean_ctor_set(v___x_222_, 1, v_fst_219_);
lean_ctor_set(v___x_222_, 0, v_fst_209_);
v___x_226_ = v___x_222_;
goto v_reusejp_225_;
}
else
{
lean_object* v_reuseFailAlloc_230_; 
v_reuseFailAlloc_230_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_230_, 0, v_fst_209_);
lean_ctor_set(v_reuseFailAlloc_230_, 1, v_fst_219_);
v___x_226_ = v_reuseFailAlloc_230_;
goto v_reusejp_225_;
}
v_reusejp_225_:
{
lean_object* v___x_228_; 
if (v_isShared_213_ == 0)
{
lean_ctor_set(v___x_212_, 1, v___x_226_);
lean_ctor_set(v___x_212_, 0, v___x_224_);
v___x_228_ = v___x_212_;
goto v_reusejp_227_;
}
else
{
lean_object* v_reuseFailAlloc_229_; 
v_reuseFailAlloc_229_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_229_, 0, v___x_224_);
lean_ctor_set(v_reuseFailAlloc_229_, 1, v___x_226_);
v___x_228_ = v_reuseFailAlloc_229_;
goto v_reusejp_227_;
}
v_reusejp_227_:
{
return v___x_228_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap(lean_object* v_D_233_, lean_object* v_S_234_, lean_object* v_m_235_, lean_object* v_x_236_){
_start:
{
lean_object* v___x_237_; 
v___x_237_ = lp_TensorEngine_TensorEngine_Blocks_kap___redArg(v_S_234_, v_x_236_);
return v___x_237_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_kap___boxed(lean_object* v_D_238_, lean_object* v_S_239_, lean_object* v_m_240_, lean_object* v_x_241_){
_start:
{
lean_object* v_res_242_; 
v_res_242_ = lp_TensorEngine_TensorEngine_Blocks_kap(v_D_238_, v_S_239_, v_m_240_, v_x_241_);
lean_dec(v_m_240_);
lean_dec(v_D_238_);
return v_res_242_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW___redArg(lean_object* v_S_243_, lean_object* v_Ws_244_, lean_object* v_x_245_){
_start:
{
lean_object* v___x_246_; lean_object* v___x_247_; 
v___x_246_ = lp_TensorEngine_TensorEngine_Blocks_kap___redArg(v_S_243_, v_x_245_);
v___x_247_ = lean_apply_1(v_Ws_244_, v___x_246_);
return v___x_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW(lean_object* v_D_248_, lean_object* v_S_249_, lean_object* v_m_250_, lean_object* v_Ws_251_, lean_object* v_x_252_){
_start:
{
lean_object* v___x_253_; 
v___x_253_ = lp_TensorEngine_TensorEngine_Blocks_restrictW___redArg(v_S_249_, v_Ws_251_, v_x_252_);
return v___x_253_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_restrictW___boxed(lean_object* v_D_254_, lean_object* v_S_255_, lean_object* v_m_256_, lean_object* v_Ws_257_, lean_object* v_x_258_){
_start:
{
lean_object* v_res_259_; 
v_res_259_ = lp_TensorEngine_TensorEngine_Blocks_restrictW(v_D_254_, v_S_255_, v_m_256_, v_Ws_257_, v_x_258_);
lean_dec(v_m_256_);
lean_dec(v_D_254_);
return v_res_259_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpNet(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Embed(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
