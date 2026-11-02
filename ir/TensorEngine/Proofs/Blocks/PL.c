// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.PL
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.Embed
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rd(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM___redArg(lean_object* v_v_1_, lean_object* v_t_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_v_1_, v_t_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM(lean_object* v_D_4_, lean_object* v_k_5_, lean_object* v_v_6_, lean_object* v_t_7_){
_start:
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_1(v_v_6_, v_t_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewM___boxed(lean_object* v_D_9_, lean_object* v_k_10_, lean_object* v_v_11_, lean_object* v_t_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Blocks_viewM(v_D_9_, v_k_10_, v_v_11_, v_t_12_);
lean_dec(v_k_10_);
lean_dec(v_D_9_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB(lean_object* v_D_14_, lean_object* v_k_15_, lean_object* v_v_16_, lean_object* v_t_17_, lean_object* v_c_18_){
_start:
{
lean_object* v___x_19_; lean_object* v_toFun_20_; lean_object* v___x_22_; uint8_t v_isShared_23_; uint8_t v_isSharedCheck_30_; 
v___x_19_ = lp_mathlib_finProdFinEquiv___redArg(v_D_14_);
v_toFun_20_ = lean_ctor_get(v___x_19_, 0);
v_isSharedCheck_30_ = !lean_is_exclusive(v___x_19_);
if (v_isSharedCheck_30_ == 0)
{
lean_object* v_unused_31_; 
v_unused_31_ = lean_ctor_get(v___x_19_, 1);
lean_dec(v_unused_31_);
v___x_22_ = v___x_19_;
v_isShared_23_ = v_isSharedCheck_30_;
goto v_resetjp_21_;
}
else
{
lean_inc(v_toFun_20_);
lean_dec(v___x_19_);
v___x_22_ = lean_box(0);
v_isShared_23_ = v_isSharedCheck_30_;
goto v_resetjp_21_;
}
v_resetjp_21_:
{
lean_object* v___x_25_; 
if (v_isShared_23_ == 0)
{
lean_ctor_set(v___x_22_, 1, v_c_18_);
lean_ctor_set(v___x_22_, 0, v_t_17_);
v___x_25_ = v___x_22_;
goto v_reusejp_24_;
}
else
{
lean_object* v_reuseFailAlloc_29_; 
v_reuseFailAlloc_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_29_, 0, v_t_17_);
lean_ctor_set(v_reuseFailAlloc_29_, 1, v_c_18_);
v___x_25_ = v_reuseFailAlloc_29_;
goto v_reusejp_24_;
}
v_reusejp_24_:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
v___x_26_ = lean_apply_1(v_toFun_20_, v___x_25_);
v___x_27_ = lean_nat_add(v_k_15_, v___x_26_);
lean_dec(v___x_26_);
v___x_28_ = lean_apply_1(v_v_16_, v___x_27_);
return v___x_28_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB___boxed(lean_object* v_D_32_, lean_object* v_k_33_, lean_object* v_v_34_, lean_object* v_t_35_, lean_object* v_c_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Blocks_viewB(v_D_32_, v_k_33_, v_v_34_, v_t_35_, v_c_36_);
lean_dec(v_k_33_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg___lam__0(lean_object* v_D_38_, lean_object* v_v_39_, lean_object* v_t_40_, lean_object* v_c_41_){
_start:
{
lean_object* v___x_42_; lean_object* v_toFun_43_; lean_object* v___x_45_; uint8_t v_isShared_46_; uint8_t v_isSharedCheck_52_; 
v___x_42_ = lp_mathlib_finProdFinEquiv___redArg(v_D_38_);
v_toFun_43_ = lean_ctor_get(v___x_42_, 0);
v_isSharedCheck_52_ = !lean_is_exclusive(v___x_42_);
if (v_isSharedCheck_52_ == 0)
{
lean_object* v_unused_53_; 
v_unused_53_ = lean_ctor_get(v___x_42_, 1);
lean_dec(v_unused_53_);
v___x_45_ = v___x_42_;
v_isShared_46_ = v_isSharedCheck_52_;
goto v_resetjp_44_;
}
else
{
lean_inc(v_toFun_43_);
lean_dec(v___x_42_);
v___x_45_ = lean_box(0);
v_isShared_46_ = v_isSharedCheck_52_;
goto v_resetjp_44_;
}
v_resetjp_44_:
{
lean_object* v___x_48_; 
if (v_isShared_46_ == 0)
{
lean_ctor_set(v___x_45_, 1, v_c_41_);
lean_ctor_set(v___x_45_, 0, v_t_40_);
v___x_48_ = v___x_45_;
goto v_reusejp_47_;
}
else
{
lean_object* v_reuseFailAlloc_51_; 
v_reuseFailAlloc_51_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_51_, 0, v_t_40_);
lean_ctor_set(v_reuseFailAlloc_51_, 1, v_c_41_);
v___x_48_ = v_reuseFailAlloc_51_;
goto v_reusejp_47_;
}
v_reusejp_47_:
{
lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_49_ = lean_apply_1(v_toFun_43_, v___x_48_);
v___x_50_ = lean_apply_1(v_v_39_, v___x_49_);
return v___x_50_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg(lean_object* v_D_54_, lean_object* v_f_55_, lean_object* v_v_56_){
_start:
{
lean_object* v___f_57_; lean_object* v___x_58_; 
v___f_57_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg___lam__0), 4, 2);
lean_closure_set(v___f_57_, 0, v_D_54_);
lean_closure_set(v___f_57_, 1, v_v_56_);
v___x_58_ = lean_apply_1(v_f_55_, v___f_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat(lean_object* v_D_59_, lean_object* v_K_60_, lean_object* v_f_61_, lean_object* v_v_62_){
_start:
{
lean_object* v___x_63_; 
v___x_63_ = lp_TensorEngine_TensorEngine_Blocks_blockFlat___redArg(v_D_59_, v_f_61_, v_v_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blockFlat___boxed(lean_object* v_D_64_, lean_object* v_K_65_, lean_object* v_f_66_, lean_object* v_v_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Blocks_blockFlat(v_D_64_, v_K_65_, v_f_66_, v_v_67_);
lean_dec(v_K_65_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0(lean_object* v_a_69_, lean_object* v_v_70_, lean_object* v_c_71_){
_start:
{
lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_72_ = lean_nat_add(v_a_69_, v_c_71_);
v___x_73_ = lean_apply_1(v_v_70_, v___x_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0___boxed(lean_object* v_a_74_, lean_object* v_v_75_, lean_object* v_c_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0(v_a_74_, v_v_75_, v_c_76_);
lean_dec(v_c_76_);
lean_dec(v_a_74_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__1(lean_object* v_v_78_, lean_object* v_b_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lean_apply_1(v_v_78_, v_b_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2(lean_object* v_D_81_, lean_object* v_a_82_, lean_object* v___f_83_, lean_object* v_t_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_85_ = lean_nat_mul(v_D_81_, v_D_81_);
v___x_86_ = lean_nat_mul(v_t_84_, v___x_85_);
lean_dec(v___x_85_);
v___x_87_ = lp_TensorEngine_TensorEngine_Blocks_rd(v_a_82_, v___f_83_, v___x_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2___boxed(lean_object* v_D_88_, lean_object* v_a_89_, lean_object* v___f_90_, lean_object* v_t_91_){
_start:
{
lean_object* v_res_92_; 
v_res_92_ = lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2(v_D_88_, v_a_89_, v___f_90_, v_t_91_);
lean_dec(v_t_91_);
lean_dec(v_a_89_);
lean_dec(v_D_88_);
return v_res_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3(lean_object* v_D_93_, lean_object* v_q_94_, lean_object* v_a_95_, lean_object* v___f_96_, lean_object* v_b_97_){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v_toFun_100_; lean_object* v___x_101_; lean_object* v_fst_102_; lean_object* v_snd_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
lean_inc(v_D_93_);
v___x_98_ = lp_mathlib_finProdFinEquiv___redArg(v_D_93_);
v___x_99_ = lp_mathlib_Equiv_symm___redArg(v___x_98_);
v_toFun_100_ = lean_ctor_get(v___x_99_, 0);
lean_inc(v_toFun_100_);
lean_dec_ref(v___x_99_);
v___x_101_ = lean_apply_1(v_toFun_100_, v_q_94_);
v_fst_102_ = lean_ctor_get(v___x_101_, 0);
lean_inc(v_fst_102_);
v_snd_103_ = lean_ctor_get(v___x_101_, 1);
lean_inc(v_snd_103_);
lean_dec_ref(v___x_101_);
v___x_104_ = lean_nat_mul(v_D_93_, v_D_93_);
v___x_105_ = lean_nat_mul(v_fst_102_, v___x_104_);
lean_dec(v___x_104_);
lean_dec(v_fst_102_);
v___x_106_ = lean_nat_mul(v_D_93_, v_snd_103_);
lean_dec(v_snd_103_);
lean_dec(v_D_93_);
v___x_107_ = lean_nat_add(v_b_97_, v___x_106_);
lean_dec(v___x_106_);
v___x_108_ = lean_nat_add(v___x_105_, v___x_107_);
lean_dec(v___x_107_);
lean_dec(v___x_105_);
v___x_109_ = lp_TensorEngine_TensorEngine_Blocks_rd(v_a_95_, v___f_96_, v___x_108_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3___boxed(lean_object* v_D_110_, lean_object* v_q_111_, lean_object* v_a_112_, lean_object* v___f_113_, lean_object* v_b_114_){
_start:
{
lean_object* v_res_115_; 
v_res_115_ = lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3(v_D_110_, v_q_111_, v_a_112_, v___f_113_, v_b_114_);
lean_dec(v_b_114_);
lean_dec(v_a_112_);
return v_res_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__4(lean_object* v_D_116_, lean_object* v_a_117_, lean_object* v___f_118_, lean_object* v_q_119_){
_start:
{
lean_object* v___f_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
lean_inc(v_D_116_);
v___f_120_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__3___boxed), 5, 4);
lean_closure_set(v___f_120_, 0, v_D_116_);
lean_closure_set(v___f_120_, 1, v_q_119_);
lean_closure_set(v___f_120_, 2, v_a_117_);
lean_closure_set(v___f_120_, 3, v___f_118_);
v___x_121_ = l_List_finRange(v_D_116_);
v___x_122_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_121_, v___f_120_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap(lean_object* v_D_123_, lean_object* v_k_124_, lean_object* v_a_125_, lean_object* v_v_126_, lean_object* v_i_127_){
_start:
{
lean_object* v___f_128_; lean_object* v___f_129_; lean_object* v___f_130_; lean_object* v___f_131_; lean_object* v___x_132_; 
lean_inc(v_v_126_);
lean_inc_n(v_a_125_, 2);
v___f_128_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__0___boxed), 3, 2);
lean_closure_set(v___f_128_, 0, v_a_125_);
lean_closure_set(v___f_128_, 1, v_v_126_);
v___f_129_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__1), 2, 1);
lean_closure_set(v___f_129_, 0, v_v_126_);
lean_inc(v_D_123_);
v___f_130_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__2___boxed), 4, 3);
lean_closure_set(v___f_130_, 0, v_D_123_);
lean_closure_set(v___f_130_, 1, v_a_125_);
lean_closure_set(v___f_130_, 2, v___f_129_);
v___f_131_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMap___lam__4), 4, 3);
lean_closure_set(v___f_131_, 0, v_D_123_);
lean_closure_set(v___f_131_, 1, v_a_125_);
lean_closure_set(v___f_131_, 2, v___f_128_);
v___x_132_ = l_Fin_addCases___redArg(v_k_124_, v___f_130_, v___f_131_, v_i_127_);
return v___x_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMap___boxed(lean_object* v_D_133_, lean_object* v_k_134_, lean_object* v_a_135_, lean_object* v_v_136_, lean_object* v_i_137_){
_start:
{
lean_object* v_res_138_; 
v_res_138_ = lp_TensorEngine_TensorEngine_Blocks_asmMap(v_D_133_, v_k_134_, v_a_135_, v_v_136_, v_i_137_);
lean_dec(v_k_134_);
return v_res_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0(lean_object* v_D_139_, lean_object* v_q_140_, lean_object* v_K_141_, lean_object* v_u_142_, lean_object* v_b_143_){
_start:
{
lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v_toFun_147_; lean_object* v___x_148_; lean_object* v_fst_149_; lean_object* v_snd_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_144_ = lean_nat_mul(v_D_139_, v_D_139_);
lean_inc(v_D_139_);
v___x_145_ = lp_mathlib_finProdFinEquiv___redArg(v_D_139_);
v___x_146_ = lp_mathlib_Equiv_symm___redArg(v___x_145_);
v_toFun_147_ = lean_ctor_get(v___x_146_, 0);
lean_inc(v_toFun_147_);
lean_dec_ref(v___x_146_);
v___x_148_ = lean_apply_1(v_toFun_147_, v_q_140_);
v_fst_149_ = lean_ctor_get(v___x_148_, 0);
lean_inc(v_fst_149_);
v_snd_150_ = lean_ctor_get(v___x_148_, 1);
lean_inc(v_snd_150_);
lean_dec_ref(v___x_148_);
v___x_151_ = lean_nat_mul(v_K_141_, v___x_144_);
v___x_152_ = lean_nat_mul(v_fst_149_, v___x_144_);
lean_dec(v___x_144_);
lean_dec(v_fst_149_);
v___x_153_ = lean_nat_mul(v_D_139_, v_snd_150_);
lean_dec(v_snd_150_);
lean_dec(v_D_139_);
v___x_154_ = lean_nat_add(v_b_143_, v___x_153_);
lean_dec(v___x_153_);
v___x_155_ = lean_nat_add(v___x_152_, v___x_154_);
lean_dec(v___x_154_);
lean_dec(v___x_152_);
v___x_156_ = lp_TensorEngine_TensorEngine_Blocks_rd(v___x_151_, v_u_142_, v___x_155_);
lean_dec(v___x_151_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0___boxed(lean_object* v_D_157_, lean_object* v_q_158_, lean_object* v_K_159_, lean_object* v_u_160_, lean_object* v_b_161_){
_start:
{
lean_object* v_res_162_; 
v_res_162_ = lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0(v_D_157_, v_q_158_, v_K_159_, v_u_160_, v_b_161_);
lean_dec(v_b_161_);
lean_dec(v_K_159_);
return v_res_162_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asmMapT(lean_object* v_D_163_, lean_object* v_K_164_, lean_object* v_u_165_, lean_object* v_q_166_){
_start:
{
lean_object* v___f_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
lean_inc(v_D_163_);
v___f_167_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asmMapT___lam__0___boxed), 5, 4);
lean_closure_set(v___f_167_, 0, v_D_163_);
lean_closure_set(v___f_167_, 1, v_q_166_);
lean_closure_set(v___f_167_, 2, v_K_164_);
lean_closure_set(v___f_167_, 3, v_u_165_);
v___x_168_ = l_List_finRange(v_D_163_);
v___x_169_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_168_, v___f_167_);
return v___x_169_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Embed(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PL(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Embed(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
