// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.GqaWit
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.FixedKV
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_keyOf(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qOf(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap(lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(2u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(6u);
v___x_5_ = lean_unsigned_to_nat(3u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2(void){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lean_unsigned_to_nat(6u);
v___x_8_ = lean_unsigned_to_nat(2u);
v___x_9_ = lean_nat_mod(v___x_8_, v___x_7_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_keyOf(lean_object* v_dh_10_, lean_object* v_00_u03be_11_, lean_object* v_i_12_){
_start:
{
lean_object* v_fst_13_; lean_object* v_snd_14_; lean_object* v___x_16_; uint8_t v_isShared_17_; uint8_t v_isSharedCheck_31_; 
v_fst_13_ = lean_ctor_get(v_i_12_, 0);
v_snd_14_ = lean_ctor_get(v_i_12_, 1);
v_isSharedCheck_31_ = !lean_is_exclusive(v_i_12_);
if (v_isSharedCheck_31_ == 0)
{
v___x_16_ = v_i_12_;
v_isShared_17_ = v_isSharedCheck_31_;
goto v_resetjp_15_;
}
else
{
lean_inc(v_snd_14_);
lean_inc(v_fst_13_);
lean_dec(v_i_12_);
v___x_16_ = lean_box(0);
v_isShared_17_ = v_isSharedCheck_31_;
goto v_resetjp_15_;
}
v_resetjp_15_:
{
lean_object* v___x_18_; lean_object* v___y_20_; lean_object* v___x_27_; uint8_t v___x_28_; 
v___x_18_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_10_);
v___x_27_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0);
v___x_28_ = lean_nat_dec_eq(v_fst_13_, v___x_27_);
lean_dec(v_fst_13_);
if (v___x_28_ == 0)
{
lean_object* v___x_29_; 
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1);
v___y_20_ = v___x_29_;
goto v___jp_19_;
}
else
{
lean_object* v___x_30_; 
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2);
v___y_20_ = v___x_30_;
goto v___jp_19_;
}
v___jp_19_:
{
lean_object* v_toFun_21_; lean_object* v___x_23_; 
v_toFun_21_ = lean_ctor_get(v___x_18_, 0);
lean_inc(v_toFun_21_);
lean_dec_ref(v___x_18_);
lean_inc(v___y_20_);
if (v_isShared_17_ == 0)
{
lean_ctor_set(v___x_16_, 0, v___y_20_);
v___x_23_ = v___x_16_;
goto v_reusejp_22_;
}
else
{
lean_object* v_reuseFailAlloc_26_; 
v_reuseFailAlloc_26_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_26_, 0, v___y_20_);
lean_ctor_set(v_reuseFailAlloc_26_, 1, v_snd_14_);
v___x_23_ = v_reuseFailAlloc_26_;
goto v_reusejp_22_;
}
v_reusejp_22_:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = lean_apply_1(v_toFun_21_, v___x_23_);
v___x_25_ = lean_apply_1(v_00_u03be_11_, v___x_24_);
return v___x_25_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qOf(lean_object* v_dh_32_, lean_object* v_a_33_, lean_object* v_00_u03be_34_, lean_object* v_c_35_){
_start:
{
lean_object* v___x_36_; lean_object* v_toFun_37_; lean_object* v___x_39_; uint8_t v_isShared_40_; uint8_t v_isSharedCheck_46_; 
v___x_36_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_32_);
v_toFun_37_ = lean_ctor_get(v___x_36_, 0);
v_isSharedCheck_46_ = !lean_is_exclusive(v___x_36_);
if (v_isSharedCheck_46_ == 0)
{
lean_object* v_unused_47_; 
v_unused_47_ = lean_ctor_get(v___x_36_, 1);
lean_dec(v_unused_47_);
v___x_39_ = v___x_36_;
v_isShared_40_ = v_isSharedCheck_46_;
goto v_resetjp_38_;
}
else
{
lean_inc(v_toFun_37_);
lean_dec(v___x_36_);
v___x_39_ = lean_box(0);
v_isShared_40_ = v_isSharedCheck_46_;
goto v_resetjp_38_;
}
v_resetjp_38_:
{
lean_object* v___x_42_; 
if (v_isShared_40_ == 0)
{
lean_ctor_set(v___x_39_, 1, v_c_35_);
lean_ctor_set(v___x_39_, 0, v_a_33_);
v___x_42_ = v___x_39_;
goto v_reusejp_41_;
}
else
{
lean_object* v_reuseFailAlloc_45_; 
v_reuseFailAlloc_45_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_45_, 0, v_a_33_);
lean_ctor_set(v_reuseFailAlloc_45_, 1, v_c_35_);
v___x_42_ = v_reuseFailAlloc_45_;
goto v_reusejp_41_;
}
v_reusejp_41_:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_apply_1(v_toFun_37_, v___x_42_);
v___x_44_ = lean_apply_1(v_00_u03be_34_, v___x_43_);
return v___x_44_;
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_48_ = lean_unsigned_to_nat(6u);
v___x_49_ = lean_unsigned_to_nat(1u);
v___x_50_ = lean_nat_mod(v___x_49_, v___x_48_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1(void){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_51_ = lean_unsigned_to_nat(6u);
v___x_52_ = lean_unsigned_to_nat(5u);
v___x_53_ = lean_nat_mod(v___x_52_, v___x_51_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gIdx(lean_object* v_dh_54_, lean_object* v_x_55_){
_start:
{
if (lean_obj_tag(v_x_55_) == 0)
{
lean_object* v_val_56_; 
v_val_56_ = lean_ctor_get(v_x_55_, 0);
lean_inc(v_val_56_);
lean_dec_ref_known(v_x_55_, 1);
if (lean_obj_tag(v_val_56_) == 0)
{
lean_object* v_val_57_; lean_object* v___x_58_; lean_object* v_toFun_59_; lean_object* v___x_61_; uint8_t v_isShared_62_; uint8_t v_isSharedCheck_68_; 
v_val_57_ = lean_ctor_get(v_val_56_, 0);
lean_inc(v_val_57_);
lean_dec_ref_known(v_val_56_, 1);
v___x_58_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_54_);
v_toFun_59_ = lean_ctor_get(v___x_58_, 0);
v_isSharedCheck_68_ = !lean_is_exclusive(v___x_58_);
if (v_isSharedCheck_68_ == 0)
{
lean_object* v_unused_69_; 
v_unused_69_ = lean_ctor_get(v___x_58_, 1);
lean_dec(v_unused_69_);
v___x_61_ = v___x_58_;
v_isShared_62_ = v_isSharedCheck_68_;
goto v_resetjp_60_;
}
else
{
lean_inc(v_toFun_59_);
lean_dec(v___x_58_);
v___x_61_ = lean_box(0);
v_isShared_62_ = v_isSharedCheck_68_;
goto v_resetjp_60_;
}
v_resetjp_60_:
{
lean_object* v___x_63_; lean_object* v___x_65_; 
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__0);
if (v_isShared_62_ == 0)
{
lean_ctor_set(v___x_61_, 1, v_val_57_);
lean_ctor_set(v___x_61_, 0, v___x_63_);
v___x_65_ = v___x_61_;
goto v_reusejp_64_;
}
else
{
lean_object* v_reuseFailAlloc_67_; 
v_reuseFailAlloc_67_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_67_, 0, v___x_63_);
lean_ctor_set(v_reuseFailAlloc_67_, 1, v_val_57_);
v___x_65_ = v_reuseFailAlloc_67_;
goto v_reusejp_64_;
}
v_reusejp_64_:
{
lean_object* v___x_66_; 
v___x_66_ = lean_apply_1(v_toFun_59_, v___x_65_);
return v___x_66_;
}
}
}
else
{
lean_object* v_val_70_; lean_object* v___x_71_; lean_object* v_toFun_72_; lean_object* v___x_74_; uint8_t v_isShared_75_; uint8_t v_isSharedCheck_81_; 
v_val_70_ = lean_ctor_get(v_val_56_, 0);
lean_inc(v_val_70_);
lean_dec_ref_known(v_val_56_, 1);
v___x_71_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_54_);
v_toFun_72_ = lean_ctor_get(v___x_71_, 0);
v_isSharedCheck_81_ = !lean_is_exclusive(v___x_71_);
if (v_isSharedCheck_81_ == 0)
{
lean_object* v_unused_82_; 
v_unused_82_ = lean_ctor_get(v___x_71_, 1);
lean_dec(v_unused_82_);
v___x_74_ = v___x_71_;
v_isShared_75_ = v_isSharedCheck_81_;
goto v_resetjp_73_;
}
else
{
lean_inc(v_toFun_72_);
lean_dec(v___x_71_);
v___x_74_ = lean_box(0);
v_isShared_75_ = v_isSharedCheck_81_;
goto v_resetjp_73_;
}
v_resetjp_73_:
{
lean_object* v___x_76_; lean_object* v___x_78_; 
v___x_76_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1, &lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_gIdx___closed__1);
if (v_isShared_75_ == 0)
{
lean_ctor_set(v___x_74_, 1, v_val_70_);
lean_ctor_set(v___x_74_, 0, v___x_76_);
v___x_78_ = v___x_74_;
goto v_reusejp_77_;
}
else
{
lean_object* v_reuseFailAlloc_80_; 
v_reuseFailAlloc_80_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_80_, 0, v___x_76_);
lean_ctor_set(v_reuseFailAlloc_80_, 1, v_val_70_);
v___x_78_ = v_reuseFailAlloc_80_;
goto v_reusejp_77_;
}
v_reusejp_77_:
{
lean_object* v___x_79_; 
v___x_79_ = lean_apply_1(v_toFun_72_, v___x_78_);
return v___x_79_;
}
}
}
}
else
{
lean_object* v_val_83_; lean_object* v_fst_84_; lean_object* v_snd_85_; lean_object* v___x_87_; uint8_t v_isShared_88_; uint8_t v_isSharedCheck_101_; 
v_val_83_ = lean_ctor_get(v_x_55_, 0);
lean_inc(v_val_83_);
lean_dec_ref_known(v_x_55_, 1);
v_fst_84_ = lean_ctor_get(v_val_83_, 0);
v_snd_85_ = lean_ctor_get(v_val_83_, 1);
v_isSharedCheck_101_ = !lean_is_exclusive(v_val_83_);
if (v_isSharedCheck_101_ == 0)
{
v___x_87_ = v_val_83_;
v_isShared_88_ = v_isSharedCheck_101_;
goto v_resetjp_86_;
}
else
{
lean_inc(v_snd_85_);
lean_inc(v_fst_84_);
lean_dec(v_val_83_);
v___x_87_ = lean_box(0);
v_isShared_88_ = v_isSharedCheck_101_;
goto v_resetjp_86_;
}
v_resetjp_86_:
{
lean_object* v___x_89_; lean_object* v___y_91_; lean_object* v___x_97_; uint8_t v___x_98_; 
v___x_89_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_54_);
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__0);
v___x_98_ = lean_nat_dec_eq(v_fst_84_, v___x_97_);
lean_dec(v_fst_84_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; 
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__1);
v___y_91_ = v___x_99_;
goto v___jp_90_;
}
else
{
lean_object* v___x_100_; 
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2, &lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_keyOf___closed__2);
v___y_91_ = v___x_100_;
goto v___jp_90_;
}
v___jp_90_:
{
lean_object* v_toFun_92_; lean_object* v___x_94_; 
v_toFun_92_ = lean_ctor_get(v___x_89_, 0);
lean_inc(v_toFun_92_);
lean_dec_ref(v___x_89_);
lean_inc(v___y_91_);
if (v_isShared_88_ == 0)
{
lean_ctor_set(v___x_87_, 0, v___y_91_);
v___x_94_ = v___x_87_;
goto v_reusejp_93_;
}
else
{
lean_object* v_reuseFailAlloc_96_; 
v_reuseFailAlloc_96_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_96_, 0, v___y_91_);
lean_ctor_set(v_reuseFailAlloc_96_, 1, v_snd_85_);
v___x_94_ = v_reuseFailAlloc_96_;
goto v_reusejp_93_;
}
v_reusejp_93_:
{
lean_object* v___x_95_; 
v___x_95_ = lean_apply_1(v_toFun_92_, v___x_94_);
return v___x_95_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter___redArg(lean_object* v_x_102_, lean_object* v_h__1_103_, lean_object* v_h__2_104_, lean_object* v_h__3_105_){
_start:
{
if (lean_obj_tag(v_x_102_) == 0)
{
lean_object* v_val_106_; 
lean_dec(v_h__3_105_);
v_val_106_ = lean_ctor_get(v_x_102_, 0);
lean_inc(v_val_106_);
lean_dec_ref_known(v_x_102_, 1);
if (lean_obj_tag(v_val_106_) == 0)
{
lean_object* v_val_107_; lean_object* v___x_108_; 
lean_dec(v_h__2_104_);
v_val_107_ = lean_ctor_get(v_val_106_, 0);
lean_inc(v_val_107_);
lean_dec_ref_known(v_val_106_, 1);
v___x_108_ = lean_apply_1(v_h__1_103_, v_val_107_);
return v___x_108_;
}
else
{
lean_object* v_val_109_; lean_object* v___x_110_; 
lean_dec(v_h__1_103_);
v_val_109_ = lean_ctor_get(v_val_106_, 0);
lean_inc(v_val_109_);
lean_dec_ref_known(v_val_106_, 1);
v___x_110_ = lean_apply_1(v_h__2_104_, v_val_109_);
return v___x_110_;
}
}
else
{
lean_object* v_val_111_; lean_object* v_fst_112_; lean_object* v_snd_113_; lean_object* v___x_114_; 
lean_dec(v_h__2_104_);
lean_dec(v_h__1_103_);
v_val_111_ = lean_ctor_get(v_x_102_, 0);
lean_inc(v_val_111_);
lean_dec_ref_known(v_x_102_, 1);
v_fst_112_ = lean_ctor_get(v_val_111_, 0);
lean_inc(v_fst_112_);
v_snd_113_ = lean_ctor_get(v_val_111_, 1);
lean_inc(v_snd_113_);
lean_dec(v_val_111_);
v___x_114_ = lean_apply_2(v_h__3_105_, v_fst_112_, v_snd_113_);
return v___x_114_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter(lean_object* v_dh_115_, lean_object* v_motive_116_, lean_object* v_x_117_, lean_object* v_h__1_118_, lean_object* v_h__2_119_, lean_object* v_h__3_120_){
_start:
{
if (lean_obj_tag(v_x_117_) == 0)
{
lean_object* v_val_121_; 
lean_dec(v_h__3_120_);
v_val_121_ = lean_ctor_get(v_x_117_, 0);
lean_inc(v_val_121_);
lean_dec_ref_known(v_x_117_, 1);
if (lean_obj_tag(v_val_121_) == 0)
{
lean_object* v_val_122_; lean_object* v___x_123_; 
lean_dec(v_h__2_119_);
v_val_122_ = lean_ctor_get(v_val_121_, 0);
lean_inc(v_val_122_);
lean_dec_ref_known(v_val_121_, 1);
v___x_123_ = lean_apply_1(v_h__1_118_, v_val_122_);
return v___x_123_;
}
else
{
lean_object* v_val_124_; lean_object* v___x_125_; 
lean_dec(v_h__1_118_);
v_val_124_ = lean_ctor_get(v_val_121_, 0);
lean_inc(v_val_124_);
lean_dec_ref_known(v_val_121_, 1);
v___x_125_ = lean_apply_1(v_h__2_119_, v_val_124_);
return v___x_125_;
}
}
else
{
lean_object* v_val_126_; lean_object* v_fst_127_; lean_object* v_snd_128_; lean_object* v___x_129_; 
lean_dec(v_h__2_119_);
lean_dec(v_h__1_118_);
v_val_126_ = lean_ctor_get(v_x_117_, 0);
lean_inc(v_val_126_);
lean_dec_ref_known(v_x_117_, 1);
v_fst_127_ = lean_ctor_get(v_val_126_, 0);
lean_inc(v_fst_127_);
v_snd_128_ = lean_ctor_get(v_val_126_, 1);
lean_inc(v_snd_128_);
lean_dec(v_val_126_);
v___x_129_ = lean_apply_2(v_h__3_120_, v_fst_127_, v_snd_128_);
return v___x_129_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter___boxed(lean_object* v_dh_130_, lean_object* v_motive_131_, lean_object* v_x_132_, lean_object* v_h__1_133_, lean_object* v_h__2_134_, lean_object* v_h__3_135_){
_start:
{
lean_object* v_res_136_; 
v_res_136_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaWit_0__TensorEngine_Blocks_gIdx_match__1_splitter(v_dh_130_, v_motive_131_, v_x_132_, v_h__1_133_, v_h__2_134_, v_h__3_135_);
lean_dec(v_dh_130_);
return v_res_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__0(lean_object* v_dh_137_, lean_object* v_x_138_, lean_object* v_a_139_){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_140_, 0, v_a_139_);
v___x_141_ = lp_TensorEngine_TensorEngine_Blocks_gIdx(v_dh_137_, v___x_140_);
v___x_142_ = lean_apply_1(v_x_138_, v___x_141_);
return v___x_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__1(lean_object* v_dh_143_, lean_object* v_x_144_, lean_object* v_b_145_){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_146_, 0, v_b_145_);
v___x_147_ = lp_TensorEngine_TensorEngine_Blocks_gIdx(v_dh_143_, v___x_146_);
v___x_148_ = lean_apply_1(v_x_144_, v___x_147_);
return v___x_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tripleMap(lean_object* v_dh_149_, lean_object* v_x_150_){
_start:
{
lean_object* v___f_151_; lean_object* v___f_152_; lean_object* v___x_153_; 
lean_inc(v_x_150_);
lean_inc(v_dh_149_);
v___f_151_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__0), 3, 2);
lean_closure_set(v___f_151_, 0, v_dh_149_);
lean_closure_set(v___f_151_, 1, v_x_150_);
v___f_152_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_tripleMap___lam__1), 3, 2);
lean_closure_set(v___f_152_, 0, v_dh_149_);
lean_closure_set(v___f_152_, 1, v_x_150_);
v___x_153_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_153_, 0, v___f_151_);
lean_ctor_set(v___x_153_, 1, v___f_152_);
return v___x_153_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_FixedKV(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaWit(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_FixedKV(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
