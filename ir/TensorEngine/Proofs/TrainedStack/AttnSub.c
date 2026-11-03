// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.AttnSub
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.TrainedAttention.NormDet public import TensorEngine.Proofs.TrainedStack.AttnOps public import TensorEngine.Proofs.TrainedStack.PairStack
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice___redArg(lean_object* v_e_1_, lean_object* v_x_2_, lean_object* v_h_3_, lean_object* v_o_4_){
_start:
{
lean_object* v___x_5_; lean_object* v_toFun_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_15_; 
v___x_5_ = lp_mathlib_Equiv_symm___redArg(v_e_1_);
v_toFun_6_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_15_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_15_ == 0)
{
lean_object* v_unused_16_; 
v_unused_16_ = lean_ctor_get(v___x_5_, 1);
lean_dec(v_unused_16_);
v___x_8_ = v___x_5_;
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_toFun_6_);
lean_dec(v___x_5_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v___x_11_; 
if (v_isShared_9_ == 0)
{
lean_ctor_set(v___x_8_, 1, v_o_4_);
lean_ctor_set(v___x_8_, 0, v_h_3_);
v___x_11_ = v___x_8_;
goto v_reusejp_10_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_h_3_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_o_4_);
v___x_11_ = v_reuseFailAlloc_14_;
goto v_reusejp_10_;
}
v_reusejp_10_:
{
lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_12_ = lean_apply_1(v_toFun_6_, v___x_11_);
v___x_13_ = lean_apply_1(v_x_2_, v___x_12_);
return v___x_13_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice(lean_object* v_n_17_, lean_object* v_H_18_, lean_object* v_D_19_, lean_object* v_e_20_, lean_object* v_x_21_, lean_object* v_h_22_, lean_object* v_o_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice___redArg(v_e_20_, v_x_21_, v_h_22_, v_o_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice___boxed(lean_object* v_n_25_, lean_object* v_H_26_, lean_object* v_D_27_, lean_object* v_e_28_, lean_object* v_x_29_, lean_object* v_h_30_, lean_object* v_o_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_slice(v_n_25_, v_H_26_, v_D_27_, v_e_28_, v_x_29_, v_h_30_, v_o_31_);
lean_dec(v_D_27_);
lean_dec(v_H_26_);
lean_dec(v_n_25_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg(lean_object* v_00_u03b8_33_, lean_object* v_00_u03b8_x27_34_){
_start:
{
lean_object* v_g_35_; lean_object* v_q_36_; lean_object* v_k_37_; lean_object* v_v_38_; lean_object* v_fq_39_; lean_object* v_fk_40_; lean_object* v_o_41_; lean_object* v___x_43_; uint8_t v_isShared_44_; uint8_t v_isSharedCheck_48_; 
v_g_35_ = lean_ctor_get(v_00_u03b8_33_, 0);
v_q_36_ = lean_ctor_get(v_00_u03b8_33_, 1);
v_k_37_ = lean_ctor_get(v_00_u03b8_33_, 2);
v_v_38_ = lean_ctor_get(v_00_u03b8_33_, 3);
v_fq_39_ = lean_ctor_get(v_00_u03b8_33_, 5);
v_fk_40_ = lean_ctor_get(v_00_u03b8_33_, 6);
v_o_41_ = lean_ctor_get(v_00_u03b8_x27_34_, 4);
v_isSharedCheck_48_ = !lean_is_exclusive(v_00_u03b8_x27_34_);
if (v_isSharedCheck_48_ == 0)
{
lean_object* v_unused_49_; lean_object* v_unused_50_; lean_object* v_unused_51_; lean_object* v_unused_52_; lean_object* v_unused_53_; lean_object* v_unused_54_; 
v_unused_49_ = lean_ctor_get(v_00_u03b8_x27_34_, 6);
lean_dec(v_unused_49_);
v_unused_50_ = lean_ctor_get(v_00_u03b8_x27_34_, 5);
lean_dec(v_unused_50_);
v_unused_51_ = lean_ctor_get(v_00_u03b8_x27_34_, 3);
lean_dec(v_unused_51_);
v_unused_52_ = lean_ctor_get(v_00_u03b8_x27_34_, 2);
lean_dec(v_unused_52_);
v_unused_53_ = lean_ctor_get(v_00_u03b8_x27_34_, 1);
lean_dec(v_unused_53_);
v_unused_54_ = lean_ctor_get(v_00_u03b8_x27_34_, 0);
lean_dec(v_unused_54_);
v___x_43_ = v_00_u03b8_x27_34_;
v_isShared_44_ = v_isSharedCheck_48_;
goto v_resetjp_42_;
}
else
{
lean_inc(v_o_41_);
lean_dec(v_00_u03b8_x27_34_);
v___x_43_ = lean_box(0);
v_isShared_44_ = v_isSharedCheck_48_;
goto v_resetjp_42_;
}
v_resetjp_42_:
{
lean_object* v___x_46_; 
lean_inc(v_fk_40_);
lean_inc(v_fq_39_);
lean_inc(v_v_38_);
lean_inc(v_k_37_);
lean_inc(v_q_36_);
lean_inc(v_g_35_);
if (v_isShared_44_ == 0)
{
lean_ctor_set(v___x_43_, 6, v_fk_40_);
lean_ctor_set(v___x_43_, 5, v_fq_39_);
lean_ctor_set(v___x_43_, 3, v_v_38_);
lean_ctor_set(v___x_43_, 2, v_k_37_);
lean_ctor_set(v___x_43_, 1, v_q_36_);
lean_ctor_set(v___x_43_, 0, v_g_35_);
v___x_46_ = v___x_43_;
goto v_reusejp_45_;
}
else
{
lean_object* v_reuseFailAlloc_47_; 
v_reuseFailAlloc_47_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_47_, 0, v_g_35_);
lean_ctor_set(v_reuseFailAlloc_47_, 1, v_q_36_);
lean_ctor_set(v_reuseFailAlloc_47_, 2, v_k_37_);
lean_ctor_set(v_reuseFailAlloc_47_, 3, v_v_38_);
lean_ctor_set(v_reuseFailAlloc_47_, 4, v_o_41_);
lean_ctor_set(v_reuseFailAlloc_47_, 5, v_fq_39_);
lean_ctor_set(v_reuseFailAlloc_47_, 6, v_fk_40_);
v___x_46_ = v_reuseFailAlloc_47_;
goto v_reusejp_45_;
}
v_reusejp_45_:
{
return v___x_46_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg___boxed(lean_object* v_00_u03b8_55_, lean_object* v_00_u03b8_x27_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg(v_00_u03b8_55_, v_00_u03b8_x27_56_);
lean_dec_ref(v_00_u03b8_55_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO(lean_object* v_n_58_, lean_object* v_00_u03b8_59_, lean_object* v_00_u03b8_x27_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___redArg(v_00_u03b8_59_, v_00_u03b8_x27_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO___boxed(lean_object* v_n_62_, lean_object* v_00_u03b8_63_, lean_object* v_00_u03b8_x27_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybO(v_n_62_, v_00_u03b8_63_, v_00_u03b8_x27_64_);
lean_dec_ref(v_00_u03b8_63_);
lean_dec(v_n_62_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg(lean_object* v_00_u03b8_66_, lean_object* v_00_u03b8_x27_67_){
_start:
{
lean_object* v_g_68_; lean_object* v_q_69_; lean_object* v_k_70_; lean_object* v_fq_71_; lean_object* v_fk_72_; lean_object* v_v_73_; lean_object* v_o_74_; lean_object* v___x_76_; uint8_t v_isShared_77_; uint8_t v_isSharedCheck_81_; 
v_g_68_ = lean_ctor_get(v_00_u03b8_66_, 0);
v_q_69_ = lean_ctor_get(v_00_u03b8_66_, 1);
v_k_70_ = lean_ctor_get(v_00_u03b8_66_, 2);
v_fq_71_ = lean_ctor_get(v_00_u03b8_66_, 5);
v_fk_72_ = lean_ctor_get(v_00_u03b8_66_, 6);
v_v_73_ = lean_ctor_get(v_00_u03b8_x27_67_, 3);
v_o_74_ = lean_ctor_get(v_00_u03b8_x27_67_, 4);
v_isSharedCheck_81_ = !lean_is_exclusive(v_00_u03b8_x27_67_);
if (v_isSharedCheck_81_ == 0)
{
lean_object* v_unused_82_; lean_object* v_unused_83_; lean_object* v_unused_84_; lean_object* v_unused_85_; lean_object* v_unused_86_; 
v_unused_82_ = lean_ctor_get(v_00_u03b8_x27_67_, 6);
lean_dec(v_unused_82_);
v_unused_83_ = lean_ctor_get(v_00_u03b8_x27_67_, 5);
lean_dec(v_unused_83_);
v_unused_84_ = lean_ctor_get(v_00_u03b8_x27_67_, 2);
lean_dec(v_unused_84_);
v_unused_85_ = lean_ctor_get(v_00_u03b8_x27_67_, 1);
lean_dec(v_unused_85_);
v_unused_86_ = lean_ctor_get(v_00_u03b8_x27_67_, 0);
lean_dec(v_unused_86_);
v___x_76_ = v_00_u03b8_x27_67_;
v_isShared_77_ = v_isSharedCheck_81_;
goto v_resetjp_75_;
}
else
{
lean_inc(v_o_74_);
lean_inc(v_v_73_);
lean_dec(v_00_u03b8_x27_67_);
v___x_76_ = lean_box(0);
v_isShared_77_ = v_isSharedCheck_81_;
goto v_resetjp_75_;
}
v_resetjp_75_:
{
lean_object* v___x_79_; 
lean_inc(v_fk_72_);
lean_inc(v_fq_71_);
lean_inc(v_k_70_);
lean_inc(v_q_69_);
lean_inc(v_g_68_);
if (v_isShared_77_ == 0)
{
lean_ctor_set(v___x_76_, 6, v_fk_72_);
lean_ctor_set(v___x_76_, 5, v_fq_71_);
lean_ctor_set(v___x_76_, 2, v_k_70_);
lean_ctor_set(v___x_76_, 1, v_q_69_);
lean_ctor_set(v___x_76_, 0, v_g_68_);
v___x_79_ = v___x_76_;
goto v_reusejp_78_;
}
else
{
lean_object* v_reuseFailAlloc_80_; 
v_reuseFailAlloc_80_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_80_, 0, v_g_68_);
lean_ctor_set(v_reuseFailAlloc_80_, 1, v_q_69_);
lean_ctor_set(v_reuseFailAlloc_80_, 2, v_k_70_);
lean_ctor_set(v_reuseFailAlloc_80_, 3, v_v_73_);
lean_ctor_set(v_reuseFailAlloc_80_, 4, v_o_74_);
lean_ctor_set(v_reuseFailAlloc_80_, 5, v_fq_71_);
lean_ctor_set(v_reuseFailAlloc_80_, 6, v_fk_72_);
v___x_79_ = v_reuseFailAlloc_80_;
goto v_reusejp_78_;
}
v_reusejp_78_:
{
return v___x_79_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg___boxed(lean_object* v_00_u03b8_87_, lean_object* v_00_u03b8_x27_88_){
_start:
{
lean_object* v_res_89_; 
v_res_89_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg(v_00_u03b8_87_, v_00_u03b8_x27_88_);
lean_dec_ref(v_00_u03b8_87_);
return v_res_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV(lean_object* v_n_90_, lean_object* v_00_u03b8_91_, lean_object* v_00_u03b8_x27_92_){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___redArg(v_00_u03b8_91_, v_00_u03b8_x27_92_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV___boxed(lean_object* v_n_94_, lean_object* v_00_u03b8_95_, lean_object* v_00_u03b8_x27_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybV(v_n_94_, v_00_u03b8_95_, v_00_u03b8_x27_96_);
lean_dec_ref(v_00_u03b8_95_);
lean_dec(v_n_94_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg(lean_object* v_00_u03b8_98_, lean_object* v_00_u03b8_x27_99_){
_start:
{
lean_object* v_g_100_; lean_object* v_k_101_; lean_object* v_fk_102_; lean_object* v_q_103_; lean_object* v_v_104_; lean_object* v_o_105_; lean_object* v_fq_106_; lean_object* v___x_108_; uint8_t v_isShared_109_; uint8_t v_isSharedCheck_113_; 
v_g_100_ = lean_ctor_get(v_00_u03b8_98_, 0);
v_k_101_ = lean_ctor_get(v_00_u03b8_98_, 2);
v_fk_102_ = lean_ctor_get(v_00_u03b8_98_, 6);
v_q_103_ = lean_ctor_get(v_00_u03b8_x27_99_, 1);
v_v_104_ = lean_ctor_get(v_00_u03b8_x27_99_, 3);
v_o_105_ = lean_ctor_get(v_00_u03b8_x27_99_, 4);
v_fq_106_ = lean_ctor_get(v_00_u03b8_x27_99_, 5);
v_isSharedCheck_113_ = !lean_is_exclusive(v_00_u03b8_x27_99_);
if (v_isSharedCheck_113_ == 0)
{
lean_object* v_unused_114_; lean_object* v_unused_115_; lean_object* v_unused_116_; 
v_unused_114_ = lean_ctor_get(v_00_u03b8_x27_99_, 6);
lean_dec(v_unused_114_);
v_unused_115_ = lean_ctor_get(v_00_u03b8_x27_99_, 2);
lean_dec(v_unused_115_);
v_unused_116_ = lean_ctor_get(v_00_u03b8_x27_99_, 0);
lean_dec(v_unused_116_);
v___x_108_ = v_00_u03b8_x27_99_;
v_isShared_109_ = v_isSharedCheck_113_;
goto v_resetjp_107_;
}
else
{
lean_inc(v_fq_106_);
lean_inc(v_o_105_);
lean_inc(v_v_104_);
lean_inc(v_q_103_);
lean_dec(v_00_u03b8_x27_99_);
v___x_108_ = lean_box(0);
v_isShared_109_ = v_isSharedCheck_113_;
goto v_resetjp_107_;
}
v_resetjp_107_:
{
lean_object* v___x_111_; 
lean_inc(v_fk_102_);
lean_inc(v_k_101_);
lean_inc(v_g_100_);
if (v_isShared_109_ == 0)
{
lean_ctor_set(v___x_108_, 6, v_fk_102_);
lean_ctor_set(v___x_108_, 2, v_k_101_);
lean_ctor_set(v___x_108_, 0, v_g_100_);
v___x_111_ = v___x_108_;
goto v_reusejp_110_;
}
else
{
lean_object* v_reuseFailAlloc_112_; 
v_reuseFailAlloc_112_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_112_, 0, v_g_100_);
lean_ctor_set(v_reuseFailAlloc_112_, 1, v_q_103_);
lean_ctor_set(v_reuseFailAlloc_112_, 2, v_k_101_);
lean_ctor_set(v_reuseFailAlloc_112_, 3, v_v_104_);
lean_ctor_set(v_reuseFailAlloc_112_, 4, v_o_105_);
lean_ctor_set(v_reuseFailAlloc_112_, 5, v_fq_106_);
lean_ctor_set(v_reuseFailAlloc_112_, 6, v_fk_102_);
v___x_111_ = v_reuseFailAlloc_112_;
goto v_reusejp_110_;
}
v_reusejp_110_:
{
return v___x_111_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg___boxed(lean_object* v_00_u03b8_117_, lean_object* v_00_u03b8_x27_118_){
_start:
{
lean_object* v_res_119_; 
v_res_119_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg(v_00_u03b8_117_, v_00_u03b8_x27_118_);
lean_dec_ref(v_00_u03b8_117_);
return v_res_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ(lean_object* v_n_120_, lean_object* v_00_u03b8_121_, lean_object* v_00_u03b8_x27_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___redArg(v_00_u03b8_121_, v_00_u03b8_x27_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ___boxed(lean_object* v_n_124_, lean_object* v_00_u03b8_125_, lean_object* v_00_u03b8_x27_126_){
_start:
{
lean_object* v_res_127_; 
v_res_127_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybQ(v_n_124_, v_00_u03b8_125_, v_00_u03b8_x27_126_);
lean_dec_ref(v_00_u03b8_125_);
lean_dec(v_n_124_);
return v_res_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg(lean_object* v_00_u03b8_128_, lean_object* v_00_u03b8_x27_129_){
_start:
{
lean_object* v_g_130_; lean_object* v_q_131_; lean_object* v_k_132_; lean_object* v_v_133_; lean_object* v_o_134_; lean_object* v_fq_135_; lean_object* v_fk_136_; lean_object* v___x_138_; uint8_t v_isShared_139_; uint8_t v_isSharedCheck_143_; 
v_g_130_ = lean_ctor_get(v_00_u03b8_128_, 0);
v_q_131_ = lean_ctor_get(v_00_u03b8_x27_129_, 1);
v_k_132_ = lean_ctor_get(v_00_u03b8_x27_129_, 2);
v_v_133_ = lean_ctor_get(v_00_u03b8_x27_129_, 3);
v_o_134_ = lean_ctor_get(v_00_u03b8_x27_129_, 4);
v_fq_135_ = lean_ctor_get(v_00_u03b8_x27_129_, 5);
v_fk_136_ = lean_ctor_get(v_00_u03b8_x27_129_, 6);
v_isSharedCheck_143_ = !lean_is_exclusive(v_00_u03b8_x27_129_);
if (v_isSharedCheck_143_ == 0)
{
lean_object* v_unused_144_; 
v_unused_144_ = lean_ctor_get(v_00_u03b8_x27_129_, 0);
lean_dec(v_unused_144_);
v___x_138_ = v_00_u03b8_x27_129_;
v_isShared_139_ = v_isSharedCheck_143_;
goto v_resetjp_137_;
}
else
{
lean_inc(v_fk_136_);
lean_inc(v_fq_135_);
lean_inc(v_o_134_);
lean_inc(v_v_133_);
lean_inc(v_k_132_);
lean_inc(v_q_131_);
lean_dec(v_00_u03b8_x27_129_);
v___x_138_ = lean_box(0);
v_isShared_139_ = v_isSharedCheck_143_;
goto v_resetjp_137_;
}
v_resetjp_137_:
{
lean_object* v___x_141_; 
lean_inc(v_g_130_);
if (v_isShared_139_ == 0)
{
lean_ctor_set(v___x_138_, 0, v_g_130_);
v___x_141_ = v___x_138_;
goto v_reusejp_140_;
}
else
{
lean_object* v_reuseFailAlloc_142_; 
v_reuseFailAlloc_142_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_142_, 0, v_g_130_);
lean_ctor_set(v_reuseFailAlloc_142_, 1, v_q_131_);
lean_ctor_set(v_reuseFailAlloc_142_, 2, v_k_132_);
lean_ctor_set(v_reuseFailAlloc_142_, 3, v_v_133_);
lean_ctor_set(v_reuseFailAlloc_142_, 4, v_o_134_);
lean_ctor_set(v_reuseFailAlloc_142_, 5, v_fq_135_);
lean_ctor_set(v_reuseFailAlloc_142_, 6, v_fk_136_);
v___x_141_ = v_reuseFailAlloc_142_;
goto v_reusejp_140_;
}
v_reusejp_140_:
{
return v___x_141_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg___boxed(lean_object* v_00_u03b8_145_, lean_object* v_00_u03b8_x27_146_){
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg(v_00_u03b8_145_, v_00_u03b8_x27_146_);
lean_dec_ref(v_00_u03b8_145_);
return v_res_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK(lean_object* v_n_148_, lean_object* v_00_u03b8_149_, lean_object* v_00_u03b8_x27_150_){
_start:
{
lean_object* v___x_151_; 
v___x_151_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___redArg(v_00_u03b8_149_, v_00_u03b8_x27_150_);
return v___x_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK___boxed(lean_object* v_n_152_, lean_object* v_00_u03b8_153_, lean_object* v_00_u03b8_x27_154_){
_start:
{
lean_object* v_res_155_; 
v_res_155_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_hybK(v_n_152_, v_00_u03b8_153_, v_00_u03b8_x27_154_);
lean_dec_ref(v_00_u03b8_153_);
lean_dec(v_n_152_);
return v_res_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___redArg(lean_object* v_x_156_, lean_object* v_h__1_157_, lean_object* v_h__2_158_, lean_object* v_h__3_159_){
_start:
{
lean_object* v_zero_160_; uint8_t v_isZero_161_; 
v_zero_160_ = lean_unsigned_to_nat(0u);
v_isZero_161_ = lean_nat_dec_eq(v_x_156_, v_zero_160_);
if (v_isZero_161_ == 1)
{
lean_object* v___x_162_; lean_object* v___x_163_; 
lean_dec(v_h__3_159_);
lean_dec(v_h__2_158_);
v___x_162_ = lean_box(0);
v___x_163_ = lean_apply_1(v_h__1_157_, v___x_162_);
return v___x_163_;
}
else
{
lean_object* v_one_164_; lean_object* v_n_165_; uint8_t v_isZero_166_; 
lean_dec(v_h__1_157_);
v_one_164_ = lean_unsigned_to_nat(1u);
v_n_165_ = lean_nat_sub(v_x_156_, v_one_164_);
v_isZero_166_ = lean_nat_dec_eq(v_n_165_, v_zero_160_);
if (v_isZero_166_ == 1)
{
lean_object* v___x_167_; lean_object* v___x_168_; 
lean_dec(v_n_165_);
lean_dec(v_h__3_159_);
v___x_167_ = lean_box(0);
v___x_168_ = lean_apply_1(v_h__2_158_, v___x_167_);
return v___x_168_;
}
else
{
lean_object* v_n_169_; uint8_t v_isZero_170_; lean_object* v___x_171_; lean_object* v___x_172_; 
lean_dec(v_h__2_158_);
v_n_169_ = lean_nat_sub(v_n_165_, v_one_164_);
lean_dec(v_n_165_);
v_isZero_170_ = lean_nat_dec_eq(v_n_169_, v_zero_160_);
lean_dec(v_n_169_);
v___x_171_ = lean_box(0);
v___x_172_ = lean_apply_1(v_h__3_159_, v___x_171_);
return v___x_172_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___redArg___boxed(lean_object* v_x_173_, lean_object* v_h__1_174_, lean_object* v_h__2_175_, lean_object* v_h__3_176_){
_start:
{
lean_object* v_res_177_; 
v_res_177_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___redArg(v_x_173_, v_h__1_174_, v_h__2_175_, v_h__3_176_);
lean_dec(v_x_173_);
return v_res_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter(lean_object* v_motive_178_, lean_object* v_x_179_, lean_object* v_h__1_180_, lean_object* v_h__2_181_, lean_object* v_h__3_182_){
_start:
{
lean_object* v_zero_183_; uint8_t v_isZero_184_; 
v_zero_183_ = lean_unsigned_to_nat(0u);
v_isZero_184_ = lean_nat_dec_eq(v_x_179_, v_zero_183_);
if (v_isZero_184_ == 1)
{
lean_object* v___x_185_; lean_object* v___x_186_; 
lean_dec(v_h__3_182_);
lean_dec(v_h__2_181_);
v___x_185_ = lean_box(0);
v___x_186_ = lean_apply_1(v_h__1_180_, v___x_185_);
return v___x_186_;
}
else
{
lean_object* v_one_187_; lean_object* v_n_188_; uint8_t v_isZero_189_; 
lean_dec(v_h__1_180_);
v_one_187_ = lean_unsigned_to_nat(1u);
v_n_188_ = lean_nat_sub(v_x_179_, v_one_187_);
v_isZero_189_ = lean_nat_dec_eq(v_n_188_, v_zero_183_);
if (v_isZero_189_ == 1)
{
lean_object* v___x_190_; lean_object* v___x_191_; 
lean_dec(v_n_188_);
lean_dec(v_h__3_182_);
v___x_190_ = lean_box(0);
v___x_191_ = lean_apply_1(v_h__2_181_, v___x_190_);
return v___x_191_;
}
else
{
lean_object* v_n_192_; uint8_t v_isZero_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
lean_dec(v_h__2_181_);
v_n_192_ = lean_nat_sub(v_n_188_, v_one_187_);
lean_dec(v_n_188_);
v_isZero_193_ = lean_nat_dec_eq(v_n_192_, v_zero_183_);
lean_dec(v_n_192_);
v___x_194_ = lean_box(0);
v___x_195_ = lean_apply_1(v_h__3_182_, v___x_194_);
return v___x_195_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter___boxed(lean_object* v_motive_196_, lean_object* v_x_197_, lean_object* v_h__1_198_, lean_object* v_h__2_199_, lean_object* v_h__3_200_){
_start:
{
lean_object* v_res_201_; 
v_res_201_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedStack_AttnSub_0__TensorEngine_Rules_TrainedDeep_attnSub_match__1_splitter(v_motive_196_, v_x_197_, v_h__1_198_, v_h__2_199_, v_h__3_200_);
lean_dec(v_x_197_);
return v_res_201_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_NormDet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnOps(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_PairStack(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnSub(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_NormDet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnOps(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_PairStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
