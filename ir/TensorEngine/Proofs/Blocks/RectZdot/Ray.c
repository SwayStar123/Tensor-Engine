// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RectZdot.Ray
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Square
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_CSpec_inC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cInp___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cInp(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__5(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(lean_object* v_P_1_, lean_object* v_k_2_){
_start:
{
lean_object* v_rowC_3_; lean_object* v_colC_4_; lean_object* v_mat_5_; lean_object* v_tr_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
v_rowC_3_ = lean_ctor_get(v_P_1_, 2);
lean_inc_ref(v_rowC_3_);
v_colC_4_ = lean_ctor_get(v_P_1_, 3);
lean_inc_ref(v_colC_4_);
v_mat_5_ = lean_ctor_get(v_P_1_, 4);
lean_inc_ref(v_mat_5_);
v_tr_6_ = lean_ctor_get(v_P_1_, 5);
lean_inc_ref(v_tr_6_);
lean_dec_ref(v_P_1_);
lean_inc(v_k_2_);
v___x_7_ = lean_apply_1(v_tr_6_, v_k_2_);
v___x_8_ = lean_unbox(v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; lean_object* v___x_10_; 
lean_dec_ref(v_colC_4_);
v___x_9_ = lean_apply_1(v_mat_5_, v_k_2_);
v___x_10_ = lean_apply_1(v_rowC_3_, v___x_9_);
return v___x_10_;
}
else
{
lean_object* v___x_11_; lean_object* v___x_12_; 
lean_dec_ref(v_rowC_3_);
v___x_11_ = lean_apply_1(v_mat_5_, v_k_2_);
v___x_12_ = lean_apply_1(v_colC_4_, v___x_11_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_CSpec_inC(lean_object* v_P_13_, lean_object* v_k_14_){
_start:
{
lean_object* v_rowC_15_; lean_object* v_colC_16_; lean_object* v_mat_17_; lean_object* v_tr_18_; lean_object* v___x_19_; uint8_t v___x_20_; 
v_rowC_15_ = lean_ctor_get(v_P_13_, 2);
lean_inc_ref(v_rowC_15_);
v_colC_16_ = lean_ctor_get(v_P_13_, 3);
lean_inc_ref(v_colC_16_);
v_mat_17_ = lean_ctor_get(v_P_13_, 4);
lean_inc_ref(v_mat_17_);
v_tr_18_ = lean_ctor_get(v_P_13_, 5);
lean_inc_ref(v_tr_18_);
lean_dec_ref(v_P_13_);
lean_inc(v_k_14_);
v___x_19_ = lean_apply_1(v_tr_18_, v_k_14_);
v___x_20_ = lean_unbox(v___x_19_);
if (v___x_20_ == 0)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec_ref(v_rowC_15_);
v___x_21_ = lean_apply_1(v_mat_17_, v_k_14_);
v___x_22_ = lean_apply_1(v_colC_16_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v___x_23_; lean_object* v___x_24_; 
lean_dec_ref(v_colC_16_);
v___x_23_ = lean_apply_1(v_mat_17_, v_k_14_);
v___x_24_ = lean_apply_1(v_rowC_15_, v___x_23_);
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cInp___lam__0(lean_object* v_P_25_, lean_object* v_k_26_, lean_object* v_G_27_, lean_object* v_i_28_, lean_object* v_t_29_){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; uint8_t v___x_32_; 
lean_inc(v_t_29_);
lean_inc_ref(v_P_25_);
v___x_30_ = lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(v_P_25_, v_t_29_);
v___x_31_ = lp_TensorEngine_TensorEngine_Blocks_CSpec_inC(v_P_25_, v_k_26_);
v___x_32_ = lean_nat_dec_eq(v___x_30_, v___x_31_);
lean_dec(v___x_31_);
lean_dec(v___x_30_);
if (v___x_32_ == 0)
{
lean_object* v___x_33_; 
lean_dec(v_t_29_);
lean_dec(v_i_28_);
lean_dec(v_G_27_);
v___x_33_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_33_;
}
else
{
lean_object* v___x_34_; 
v___x_34_ = lean_apply_2(v_G_27_, v_t_29_, v_i_28_);
return v___x_34_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cInp(lean_object* v_P_35_, lean_object* v_k_36_, lean_object* v_G_37_, lean_object* v_i_38_){
_start:
{
lean_object* v_00_u03c3_39_; lean_object* v_00_u03c6_40_; lean_object* v___f_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; 
v_00_u03c3_39_ = lean_ctor_get(v_P_35_, 6);
lean_inc(v_00_u03c3_39_);
v_00_u03c6_40_ = lean_ctor_get(v_P_35_, 7);
lean_inc(v_00_u03c6_40_);
lean_inc_n(v_k_36_, 2);
v___f_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_cInp___lam__0), 5, 4);
lean_closure_set(v___f_41_, 0, v_P_35_);
lean_closure_set(v___f_41_, 1, v_k_36_);
lean_closure_set(v___f_41_, 2, v_G_37_);
lean_closure_set(v___f_41_, 3, v_i_38_);
v___x_42_ = lean_apply_1(v_00_u03c3_39_, v_k_36_);
v___x_43_ = lean_apply_2(v_00_u03c6_40_, v_k_36_, v___f_41_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___x_42_);
lean_closure_set(v___f_44_, 1, v___x_43_);
return v___f_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0(lean_object* v_x_45_, lean_object* v_x_46_, lean_object* v_x_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0___boxed(lean_object* v_x_49_, lean_object* v_x_50_, lean_object* v_x_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__0(v_x_49_, v_x_50_, v_x_51_);
lean_dec(v_x_51_);
lean_dec(v_x_50_);
lean_dec(v_x_49_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__1(lean_object* v_P_53_, lean_object* v_k_54_, lean_object* v_u_55_, lean_object* v_b_56_, lean_object* v_t_57_){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; uint8_t v___x_60_; 
lean_inc(v_t_57_);
lean_inc_ref(v_P_53_);
v___x_58_ = lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(v_P_53_, v_t_57_);
v___x_59_ = lp_TensorEngine_TensorEngine_Blocks_CSpec_inC(v_P_53_, v_k_54_);
v___x_60_ = lean_nat_dec_eq(v___x_58_, v___x_59_);
lean_dec(v___x_59_);
lean_dec(v___x_58_);
if (v___x_60_ == 0)
{
lean_object* v___x_61_; 
lean_dec(v_t_57_);
lean_dec(v_b_56_);
lean_dec(v_u_55_);
v___x_61_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_61_;
}
else
{
lean_object* v___x_62_; 
v___x_62_ = lean_apply_2(v_u_55_, v_t_57_, v_b_56_);
return v___x_62_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2(lean_object* v_P_63_, lean_object* v_00_u03c6_64_, lean_object* v_k_65_, lean_object* v_x_66_, lean_object* v_u_67_, lean_object* v_b_68_){
_start:
{
lean_object* v___f_69_; lean_object* v___x_70_; 
lean_inc(v_k_65_);
v___f_69_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__1), 5, 4);
lean_closure_set(v___f_69_, 0, v_P_63_);
lean_closure_set(v___f_69_, 1, v_k_65_);
lean_closure_set(v___f_69_, 2, v_u_67_);
lean_closure_set(v___f_69_, 3, v_b_68_);
v___x_70_ = lean_apply_2(v_00_u03c6_64_, v_k_65_, v___f_69_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2___boxed(lean_object* v_P_71_, lean_object* v_00_u03c6_72_, lean_object* v_k_73_, lean_object* v_x_74_, lean_object* v_u_75_, lean_object* v_b_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2(v_P_71_, v_00_u03c6_72_, v_k_73_, v_x_74_, v_u_75_, v_b_76_);
lean_dec(v_x_74_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__3(lean_object* v_colC_78_, lean_object* v_d_79_, lean_object* v_w_80_){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_81_ = lean_apply_1(v_colC_78_, v_w_80_);
v___x_82_ = lean_apply_1(v_d_79_, v___x_81_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__4(lean_object* v_rowC_83_, lean_object* v_d_84_, lean_object* v_w_85_){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_86_ = lean_apply_1(v_rowC_83_, v_w_85_);
v___x_87_ = lean_apply_1(v_d_84_, v___x_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__5(lean_object* v_D_88_, lean_object* v_w_89_, lean_object* v_a_90_, lean_object* v_b_91_){
_start:
{
lean_object* v___x_92_; lean_object* v_toFun_93_; lean_object* v_toFun_94_; lean_object* v___x_96_; uint8_t v_isShared_97_; uint8_t v_isSharedCheck_104_; 
v___x_92_ = lp_mathlib_finProdFinEquiv___redArg(v_D_88_);
v_toFun_93_ = lean_ctor_get(v___x_92_, 0);
lean_inc(v_toFun_93_);
v_toFun_94_ = lean_ctor_get(v___x_92_, 0);
v_isSharedCheck_104_ = !lean_is_exclusive(v___x_92_);
if (v_isSharedCheck_104_ == 0)
{
lean_object* v_unused_105_; 
v_unused_105_ = lean_ctor_get(v___x_92_, 1);
lean_dec(v_unused_105_);
v___x_96_ = v___x_92_;
v_isShared_97_ = v_isSharedCheck_104_;
goto v_resetjp_95_;
}
else
{
lean_inc(v_toFun_94_);
lean_dec(v___x_92_);
v___x_96_ = lean_box(0);
v_isShared_97_ = v_isSharedCheck_104_;
goto v_resetjp_95_;
}
v_resetjp_95_:
{
lean_object* v___x_99_; 
if (v_isShared_97_ == 0)
{
lean_ctor_set(v___x_96_, 1, v_a_90_);
lean_ctor_set(v___x_96_, 0, v_w_89_);
v___x_99_ = v___x_96_;
goto v_reusejp_98_;
}
else
{
lean_object* v_reuseFailAlloc_103_; 
v_reuseFailAlloc_103_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_103_, 0, v_w_89_);
lean_ctor_set(v_reuseFailAlloc_103_, 1, v_a_90_);
v___x_99_ = v_reuseFailAlloc_103_;
goto v_reusejp_98_;
}
v_reusejp_98_:
{
lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; 
v___x_100_ = lean_apply_1(v_toFun_93_, v___x_99_);
v___x_101_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
lean_ctor_set(v___x_101_, 1, v_b_91_);
v___x_102_ = lean_apply_1(v_toFun_94_, v___x_101_);
return v___x_102_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg(lean_object* v_P_107_, lean_object* v_D_108_, lean_object* v_d_109_){
_start:
{
lean_object* v_M_110_; lean_object* v_rowC_111_; lean_object* v_colC_112_; lean_object* v_mat_113_; lean_object* v_tr_114_; lean_object* v_00_u03c3_115_; lean_object* v_00_u03c6_116_; lean_object* v___f_117_; lean_object* v___f_118_; lean_object* v___f_119_; lean_object* v___f_120_; lean_object* v___f_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v_M_110_ = lean_ctor_get(v_P_107_, 1);
lean_inc(v_M_110_);
v_rowC_111_ = lean_ctor_get(v_P_107_, 2);
lean_inc_ref(v_rowC_111_);
v_colC_112_ = lean_ctor_get(v_P_107_, 3);
lean_inc_ref(v_colC_112_);
v_mat_113_ = lean_ctor_get(v_P_107_, 4);
lean_inc_ref(v_mat_113_);
v_tr_114_ = lean_ctor_get(v_P_107_, 5);
lean_inc_ref(v_tr_114_);
v_00_u03c3_115_ = lean_ctor_get(v_P_107_, 6);
lean_inc(v_00_u03c3_115_);
v_00_u03c6_116_ = lean_ctor_get(v_P_107_, 7);
lean_inc(v_00_u03c6_116_);
v___f_117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___closed__0));
v___f_118_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2___boxed), 6, 2);
lean_closure_set(v___f_118_, 0, v_P_107_);
lean_closure_set(v___f_118_, 1, v_00_u03c6_116_);
lean_inc_ref(v_d_109_);
v___f_119_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__3), 3, 2);
lean_closure_set(v___f_119_, 0, v_colC_112_);
lean_closure_set(v___f_119_, 1, v_d_109_);
v___f_120_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__4), 3, 2);
lean_closure_set(v___f_120_, 0, v_rowC_111_);
lean_closure_set(v___f_120_, 1, v_d_109_);
lean_inc(v_D_108_);
v___f_121_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__5), 4, 1);
lean_closure_set(v___f_121_, 0, v_D_108_);
v___x_122_ = lean_nat_mul(v_M_110_, v_D_108_);
v___x_123_ = lean_nat_mul(v___x_122_, v_D_108_);
lean_dec(v_D_108_);
lean_dec(v___x_122_);
v___x_124_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_124_, 0, v_M_110_);
lean_ctor_set(v___x_124_, 1, v___f_120_);
lean_ctor_set(v___x_124_, 2, v___f_119_);
lean_ctor_set(v___x_124_, 3, v_mat_113_);
lean_ctor_set(v___x_124_, 4, v_tr_114_);
lean_ctor_set(v___x_124_, 5, v_00_u03c3_115_);
lean_ctor_set(v___x_124_, 6, v___f_118_);
lean_ctor_set(v___x_124_, 7, v___f_117_);
lean_ctor_set(v___x_124_, 8, v___x_123_);
lean_ctor_set(v___x_124_, 9, v___f_121_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_toBlock(lean_object* v_P_125_, lean_object* v_D_126_, lean_object* v_d_127_, lean_object* v_hD_128_, lean_object* v_hd_129_){
_start:
{
lean_object* v_M_130_; lean_object* v_rowC_131_; lean_object* v_colC_132_; lean_object* v_mat_133_; lean_object* v_tr_134_; lean_object* v_00_u03c3_135_; lean_object* v_00_u03c6_136_; lean_object* v___f_137_; lean_object* v___f_138_; lean_object* v___f_139_; lean_object* v___f_140_; lean_object* v___f_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; 
v_M_130_ = lean_ctor_get(v_P_125_, 1);
lean_inc(v_M_130_);
v_rowC_131_ = lean_ctor_get(v_P_125_, 2);
lean_inc_ref(v_rowC_131_);
v_colC_132_ = lean_ctor_get(v_P_125_, 3);
lean_inc_ref(v_colC_132_);
v_mat_133_ = lean_ctor_get(v_P_125_, 4);
lean_inc_ref(v_mat_133_);
v_tr_134_ = lean_ctor_get(v_P_125_, 5);
lean_inc_ref(v_tr_134_);
v_00_u03c3_135_ = lean_ctor_get(v_P_125_, 6);
lean_inc(v_00_u03c3_135_);
v_00_u03c6_136_ = lean_ctor_get(v_P_125_, 7);
lean_inc(v_00_u03c6_136_);
v___f_137_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___closed__0));
v___f_138_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__2___boxed), 6, 2);
lean_closure_set(v___f_138_, 0, v_P_125_);
lean_closure_set(v___f_138_, 1, v_00_u03c6_136_);
lean_inc_ref(v_d_127_);
v___f_139_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__3), 3, 2);
lean_closure_set(v___f_139_, 0, v_colC_132_);
lean_closure_set(v___f_139_, 1, v_d_127_);
v___f_140_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__4), 3, 2);
lean_closure_set(v___f_140_, 0, v_rowC_131_);
lean_closure_set(v___f_140_, 1, v_d_127_);
lean_inc(v_D_126_);
v___f_141_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_toBlock___redArg___lam__5), 4, 1);
lean_closure_set(v___f_141_, 0, v_D_126_);
v___x_142_ = lean_nat_mul(v_M_130_, v_D_126_);
v___x_143_ = lean_nat_mul(v___x_142_, v_D_126_);
lean_dec(v_D_126_);
lean_dec(v___x_142_);
v___x_144_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_144_, 0, v_M_130_);
lean_ctor_set(v___x_144_, 1, v___f_140_);
lean_ctor_set(v___x_144_, 2, v___f_139_);
lean_ctor_set(v___x_144_, 3, v_mat_133_);
lean_ctor_set(v___x_144_, 4, v_tr_134_);
lean_ctor_set(v___x_144_, 5, v_00_u03c3_135_);
lean_ctor_set(v___x_144_, 6, v___f_138_);
lean_ctor_set(v___x_144_, 7, v___f_137_);
lean_ctor_set(v___x_144_, 8, v___x_143_);
lean_ctor_set(v___x_144_, 9, v___f_141_);
return v___x_144_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Square(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_Ray(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Square(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
