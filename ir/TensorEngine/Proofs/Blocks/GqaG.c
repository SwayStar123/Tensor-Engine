// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.GqaG
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.GqaWit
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqSel(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqSel___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG___redArg(lean_object* v_dh_1_, lean_object* v_h_2_, lean_object* v_c_3_){
_start:
{
lean_object* v___x_4_; lean_object* v_toFun_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_13_; 
v___x_4_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_1_);
v_toFun_5_ = lean_ctor_get(v___x_4_, 0);
v_isSharedCheck_13_ = !lean_is_exclusive(v___x_4_);
if (v_isSharedCheck_13_ == 0)
{
lean_object* v_unused_14_; 
v_unused_14_ = lean_ctor_get(v___x_4_, 1);
lean_dec(v_unused_14_);
v___x_7_ = v___x_4_;
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_toFun_5_);
lean_dec(v___x_4_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
lean_object* v___x_10_; 
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v_c_3_);
lean_ctor_set(v___x_7_, 0, v_h_2_);
v___x_10_ = v___x_7_;
goto v_reusejp_9_;
}
else
{
lean_object* v_reuseFailAlloc_12_; 
v_reuseFailAlloc_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_12_, 0, v_h_2_);
lean_ctor_set(v_reuseFailAlloc_12_, 1, v_c_3_);
v___x_10_ = v_reuseFailAlloc_12_;
goto v_reusejp_9_;
}
v_reusejp_9_:
{
lean_object* v___x_11_; 
v___x_11_ = lean_apply_1(v_toFun_5_, v___x_10_);
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG(lean_object* v_g_15_, lean_object* v_dh_16_, lean_object* v_h_17_, lean_object* v_c_18_){
_start:
{
lean_object* v___x_19_; lean_object* v_toFun_20_; lean_object* v___x_22_; uint8_t v_isShared_23_; uint8_t v_isSharedCheck_28_; 
v___x_19_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_16_);
v_toFun_20_ = lean_ctor_get(v___x_19_, 0);
v_isSharedCheck_28_ = !lean_is_exclusive(v___x_19_);
if (v_isSharedCheck_28_ == 0)
{
lean_object* v_unused_29_; 
v_unused_29_ = lean_ctor_get(v___x_19_, 1);
lean_dec(v_unused_29_);
v___x_22_ = v___x_19_;
v_isShared_23_ = v_isSharedCheck_28_;
goto v_resetjp_21_;
}
else
{
lean_inc(v_toFun_20_);
lean_dec(v___x_19_);
v___x_22_ = lean_box(0);
v_isShared_23_ = v_isSharedCheck_28_;
goto v_resetjp_21_;
}
v_resetjp_21_:
{
lean_object* v___x_25_; 
if (v_isShared_23_ == 0)
{
lean_ctor_set(v___x_22_, 1, v_c_18_);
lean_ctor_set(v___x_22_, 0, v_h_17_);
v___x_25_ = v___x_22_;
goto v_reusejp_24_;
}
else
{
lean_object* v_reuseFailAlloc_27_; 
v_reuseFailAlloc_27_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_27_, 0, v_h_17_);
lean_ctor_set(v_reuseFailAlloc_27_, 1, v_c_18_);
v___x_25_ = v_reuseFailAlloc_27_;
goto v_reusejp_24_;
}
v_reusejp_24_:
{
lean_object* v___x_26_; 
v___x_26_ = lean_apply_1(v_toFun_20_, v___x_25_);
return v___x_26_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chG___boxed(lean_object* v_g_30_, lean_object* v_dh_31_, lean_object* v_h_32_, lean_object* v_c_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Blocks_chG(v_g_30_, v_dh_31_, v_h_32_, v_c_33_);
lean_dec(v_g_30_);
return v_res_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_35_ = lean_unsigned_to_nat(6u);
v___x_36_ = lean_unsigned_to_nat(1u);
v___x_37_ = lean_nat_mod(v___x_36_, v___x_35_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg(lean_object* v_dh_38_, lean_object* v_h_39_, lean_object* v_r_40_, lean_object* v_c_41_){
_start:
{
lean_object* v___x_42_; lean_object* v_toFun_43_; lean_object* v___x_45_; uint8_t v_isShared_46_; uint8_t v_isSharedCheck_53_; 
v___x_42_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_38_);
v_toFun_43_ = lean_ctor_get(v___x_42_, 0);
v_isSharedCheck_53_ = !lean_is_exclusive(v___x_42_);
if (v_isSharedCheck_53_ == 0)
{
lean_object* v_unused_54_; 
v_unused_54_ = lean_ctor_get(v___x_42_, 1);
lean_dec(v_unused_54_);
v___x_45_ = v___x_42_;
v_isShared_46_ = v_isSharedCheck_53_;
goto v_resetjp_44_;
}
else
{
lean_inc(v_toFun_43_);
lean_dec(v___x_42_);
v___x_45_ = lean_box(0);
v_isShared_46_ = v_isSharedCheck_53_;
goto v_resetjp_44_;
}
v_resetjp_44_:
{
lean_object* v___x_47_; lean_object* v___x_49_; 
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0);
if (v_isShared_46_ == 0)
{
lean_ctor_set(v___x_45_, 1, v_c_41_);
lean_ctor_set(v___x_45_, 0, v_h_39_);
v___x_49_ = v___x_45_;
goto v_reusejp_48_;
}
else
{
lean_object* v_reuseFailAlloc_52_; 
v_reuseFailAlloc_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_52_, 0, v_h_39_);
lean_ctor_set(v_reuseFailAlloc_52_, 1, v_c_41_);
v___x_49_ = v_reuseFailAlloc_52_;
goto v_reusejp_48_;
}
v_reusejp_48_:
{
lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_50_ = lean_apply_1(v_toFun_43_, v___x_49_);
v___x_51_ = lean_apply_2(v_r_40_, v___x_47_, v___x_50_);
return v___x_51_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ(lean_object* v_g_55_, lean_object* v_dh_56_, lean_object* v_h_57_, lean_object* v_r_58_, lean_object* v_c_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg(v_dh_56_, v_h_57_, v_r_58_, v_c_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqQ___boxed(lean_object* v_g_61_, lean_object* v_dh_62_, lean_object* v_h_63_, lean_object* v_r_64_, lean_object* v_c_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Blocks_gqQ(v_g_61_, v_dh_62_, v_h_63_, v_r_64_, v_c_65_);
lean_dec(v_g_61_);
return v_res_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_unsigned_to_nat(2u);
v___x_68_ = lean_unsigned_to_nat(0u);
v___x_69_ = lean_nat_mod(v___x_68_, v___x_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_unsigned_to_nat(6u);
v___x_71_ = lean_unsigned_to_nat(3u);
v___x_72_ = lean_nat_mod(v___x_71_, v___x_70_);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2(void){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_73_ = lean_unsigned_to_nat(6u);
v___x_74_ = lean_unsigned_to_nat(2u);
v___x_75_ = lean_nat_mod(v___x_74_, v___x_73_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___redArg(lean_object* v_dh_76_, lean_object* v_h0_77_, lean_object* v_r_78_, lean_object* v_i_79_){
_start:
{
lean_object* v_fst_80_; lean_object* v_snd_81_; lean_object* v___x_83_; uint8_t v_isShared_84_; uint8_t v_isSharedCheck_98_; 
v_fst_80_ = lean_ctor_get(v_i_79_, 0);
v_snd_81_ = lean_ctor_get(v_i_79_, 1);
v_isSharedCheck_98_ = !lean_is_exclusive(v_i_79_);
if (v_isSharedCheck_98_ == 0)
{
v___x_83_ = v_i_79_;
v_isShared_84_ = v_isSharedCheck_98_;
goto v_resetjp_82_;
}
else
{
lean_inc(v_snd_81_);
lean_inc(v_fst_80_);
lean_dec(v_i_79_);
v___x_83_ = lean_box(0);
v_isShared_84_ = v_isSharedCheck_98_;
goto v_resetjp_82_;
}
v_resetjp_82_:
{
lean_object* v___y_86_; lean_object* v___x_94_; uint8_t v___x_95_; 
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0);
v___x_95_ = lean_nat_dec_eq(v_fst_80_, v___x_94_);
lean_dec(v_fst_80_);
if (v___x_95_ == 0)
{
lean_object* v___x_96_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1);
v___y_86_ = v___x_96_;
goto v___jp_85_;
}
else
{
lean_object* v___x_97_; 
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2);
v___y_86_ = v___x_97_;
goto v___jp_85_;
}
v___jp_85_:
{
lean_object* v___x_87_; lean_object* v_toFun_88_; lean_object* v___x_90_; 
v___x_87_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_76_);
v_toFun_88_ = lean_ctor_get(v___x_87_, 0);
lean_inc(v_toFun_88_);
lean_dec_ref(v___x_87_);
if (v_isShared_84_ == 0)
{
lean_ctor_set(v___x_83_, 0, v_h0_77_);
v___x_90_ = v___x_83_;
goto v_reusejp_89_;
}
else
{
lean_object* v_reuseFailAlloc_93_; 
v_reuseFailAlloc_93_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_93_, 0, v_h0_77_);
lean_ctor_set(v_reuseFailAlloc_93_, 1, v_snd_81_);
v___x_90_ = v_reuseFailAlloc_93_;
goto v_reusejp_89_;
}
v_reusejp_89_:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = lean_apply_1(v_toFun_88_, v___x_90_);
lean_inc(v___y_86_);
v___x_92_ = lean_apply_2(v_r_78_, v___y_86_, v___x_91_);
return v___x_92_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK(lean_object* v_g_99_, lean_object* v_dh_100_, lean_object* v_h0_101_, lean_object* v_r_102_, lean_object* v_i_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_TensorEngine_Blocks_gqK___redArg(v_dh_100_, v_h0_101_, v_r_102_, v_i_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqK___boxed(lean_object* v_g_105_, lean_object* v_dh_106_, lean_object* v_h0_107_, lean_object* v_r_108_, lean_object* v_i_109_){
_start:
{
lean_object* v_res_110_; 
v_res_110_ = lp_TensorEngine_TensorEngine_Blocks_gqK(v_g_105_, v_dh_106_, v_h0_107_, v_r_108_, v_i_109_);
lean_dec(v_g_105_);
return v_res_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqSel(lean_object* v_g_111_, lean_object* v_dh_112_, lean_object* v_h0_113_, lean_object* v_a_114_, lean_object* v_b_115_, lean_object* v_x_116_){
_start:
{
if (lean_obj_tag(v_x_116_) == 0)
{
lean_object* v_val_117_; 
lean_dec(v_h0_113_);
v_val_117_ = lean_ctor_get(v_x_116_, 0);
lean_inc(v_val_117_);
lean_dec_ref_known(v_x_116_, 1);
if (lean_obj_tag(v_val_117_) == 0)
{
lean_object* v_val_118_; lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v_toFun_121_; lean_object* v___x_123_; uint8_t v_isShared_124_; uint8_t v_isSharedCheck_141_; 
lean_dec(v_b_115_);
v_val_118_ = lean_ctor_get(v_val_117_, 0);
lean_inc(v_val_118_);
lean_dec_ref_known(v_val_117_, 1);
v___x_119_ = lean_nat_mul(v_g_111_, v_dh_112_);
v___x_120_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_112_);
v_toFun_121_ = lean_ctor_get(v___x_120_, 0);
v_isSharedCheck_141_ = !lean_is_exclusive(v___x_120_);
if (v_isSharedCheck_141_ == 0)
{
lean_object* v_unused_142_; 
v_unused_142_ = lean_ctor_get(v___x_120_, 1);
lean_dec(v_unused_142_);
v___x_123_ = v___x_120_;
v_isShared_124_ = v_isSharedCheck_141_;
goto v_resetjp_122_;
}
else
{
lean_inc(v_toFun_121_);
lean_dec(v___x_120_);
v___x_123_ = lean_box(0);
v_isShared_124_ = v_isSharedCheck_141_;
goto v_resetjp_122_;
}
v_resetjp_122_:
{
lean_object* v___x_125_; lean_object* v_toFun_126_; lean_object* v___x_128_; uint8_t v_isShared_129_; uint8_t v_isSharedCheck_139_; 
v___x_125_ = lp_mathlib_finProdFinEquiv___redArg(v___x_119_);
v_toFun_126_ = lean_ctor_get(v___x_125_, 0);
v_isSharedCheck_139_ = !lean_is_exclusive(v___x_125_);
if (v_isSharedCheck_139_ == 0)
{
lean_object* v_unused_140_; 
v_unused_140_ = lean_ctor_get(v___x_125_, 1);
lean_dec(v_unused_140_);
v___x_128_ = v___x_125_;
v_isShared_129_ = v_isSharedCheck_139_;
goto v_resetjp_127_;
}
else
{
lean_inc(v_toFun_126_);
lean_dec(v___x_125_);
v___x_128_ = lean_box(0);
v_isShared_129_ = v_isSharedCheck_139_;
goto v_resetjp_127_;
}
v_resetjp_127_:
{
lean_object* v___x_130_; lean_object* v___x_132_; 
v___x_130_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0);
if (v_isShared_129_ == 0)
{
lean_ctor_set(v___x_128_, 1, v_val_118_);
lean_ctor_set(v___x_128_, 0, v_a_114_);
v___x_132_ = v___x_128_;
goto v_reusejp_131_;
}
else
{
lean_object* v_reuseFailAlloc_138_; 
v_reuseFailAlloc_138_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_138_, 0, v_a_114_);
lean_ctor_set(v_reuseFailAlloc_138_, 1, v_val_118_);
v___x_132_ = v_reuseFailAlloc_138_;
goto v_reusejp_131_;
}
v_reusejp_131_:
{
lean_object* v___x_133_; lean_object* v___x_135_; 
v___x_133_ = lean_apply_1(v_toFun_121_, v___x_132_);
if (v_isShared_124_ == 0)
{
lean_ctor_set(v___x_123_, 1, v___x_133_);
lean_ctor_set(v___x_123_, 0, v___x_130_);
v___x_135_ = v___x_123_;
goto v_reusejp_134_;
}
else
{
lean_object* v_reuseFailAlloc_137_; 
v_reuseFailAlloc_137_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_137_, 0, v___x_130_);
lean_ctor_set(v_reuseFailAlloc_137_, 1, v___x_133_);
v___x_135_ = v_reuseFailAlloc_137_;
goto v_reusejp_134_;
}
v_reusejp_134_:
{
lean_object* v___x_136_; 
v___x_136_ = lean_apply_1(v_toFun_126_, v___x_135_);
return v___x_136_;
}
}
}
}
}
else
{
lean_object* v_val_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v_toFun_146_; lean_object* v___x_148_; uint8_t v_isShared_149_; uint8_t v_isSharedCheck_166_; 
lean_dec(v_a_114_);
v_val_143_ = lean_ctor_get(v_val_117_, 0);
lean_inc(v_val_143_);
lean_dec_ref_known(v_val_117_, 1);
v___x_144_ = lean_nat_mul(v_g_111_, v_dh_112_);
v___x_145_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_112_);
v_toFun_146_ = lean_ctor_get(v___x_145_, 0);
v_isSharedCheck_166_ = !lean_is_exclusive(v___x_145_);
if (v_isSharedCheck_166_ == 0)
{
lean_object* v_unused_167_; 
v_unused_167_ = lean_ctor_get(v___x_145_, 1);
lean_dec(v_unused_167_);
v___x_148_ = v___x_145_;
v_isShared_149_ = v_isSharedCheck_166_;
goto v_resetjp_147_;
}
else
{
lean_inc(v_toFun_146_);
lean_dec(v___x_145_);
v___x_148_ = lean_box(0);
v_isShared_149_ = v_isSharedCheck_166_;
goto v_resetjp_147_;
}
v_resetjp_147_:
{
lean_object* v___x_150_; lean_object* v_toFun_151_; lean_object* v___x_153_; uint8_t v_isShared_154_; uint8_t v_isSharedCheck_164_; 
v___x_150_ = lp_mathlib_finProdFinEquiv___redArg(v___x_144_);
v_toFun_151_ = lean_ctor_get(v___x_150_, 0);
v_isSharedCheck_164_ = !lean_is_exclusive(v___x_150_);
if (v_isSharedCheck_164_ == 0)
{
lean_object* v_unused_165_; 
v_unused_165_ = lean_ctor_get(v___x_150_, 1);
lean_dec(v_unused_165_);
v___x_153_ = v___x_150_;
v_isShared_154_ = v_isSharedCheck_164_;
goto v_resetjp_152_;
}
else
{
lean_inc(v_toFun_151_);
lean_dec(v___x_150_);
v___x_153_ = lean_box(0);
v_isShared_154_ = v_isSharedCheck_164_;
goto v_resetjp_152_;
}
v_resetjp_152_:
{
lean_object* v___x_155_; lean_object* v___x_157_; 
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqQ___redArg___closed__0);
if (v_isShared_154_ == 0)
{
lean_ctor_set(v___x_153_, 1, v_val_143_);
lean_ctor_set(v___x_153_, 0, v_b_115_);
v___x_157_ = v___x_153_;
goto v_reusejp_156_;
}
else
{
lean_object* v_reuseFailAlloc_163_; 
v_reuseFailAlloc_163_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_163_, 0, v_b_115_);
lean_ctor_set(v_reuseFailAlloc_163_, 1, v_val_143_);
v___x_157_ = v_reuseFailAlloc_163_;
goto v_reusejp_156_;
}
v_reusejp_156_:
{
lean_object* v___x_158_; lean_object* v___x_160_; 
v___x_158_ = lean_apply_1(v_toFun_146_, v___x_157_);
if (v_isShared_149_ == 0)
{
lean_ctor_set(v___x_148_, 1, v___x_158_);
lean_ctor_set(v___x_148_, 0, v___x_155_);
v___x_160_ = v___x_148_;
goto v_reusejp_159_;
}
else
{
lean_object* v_reuseFailAlloc_162_; 
v_reuseFailAlloc_162_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_162_, 0, v___x_155_);
lean_ctor_set(v_reuseFailAlloc_162_, 1, v___x_158_);
v___x_160_ = v_reuseFailAlloc_162_;
goto v_reusejp_159_;
}
v_reusejp_159_:
{
lean_object* v___x_161_; 
v___x_161_ = lean_apply_1(v_toFun_151_, v___x_160_);
return v___x_161_;
}
}
}
}
}
}
else
{
lean_object* v_val_168_; lean_object* v_fst_169_; lean_object* v_snd_170_; lean_object* v___x_172_; uint8_t v_isShared_173_; uint8_t v_isSharedCheck_198_; 
lean_dec(v_b_115_);
lean_dec(v_a_114_);
v_val_168_ = lean_ctor_get(v_x_116_, 0);
lean_inc(v_val_168_);
lean_dec_ref_known(v_x_116_, 1);
v_fst_169_ = lean_ctor_get(v_val_168_, 0);
v_snd_170_ = lean_ctor_get(v_val_168_, 1);
v_isSharedCheck_198_ = !lean_is_exclusive(v_val_168_);
if (v_isSharedCheck_198_ == 0)
{
v___x_172_ = v_val_168_;
v_isShared_173_ = v_isSharedCheck_198_;
goto v_resetjp_171_;
}
else
{
lean_inc(v_snd_170_);
lean_inc(v_fst_169_);
lean_dec(v_val_168_);
v___x_172_ = lean_box(0);
v_isShared_173_ = v_isSharedCheck_198_;
goto v_resetjp_171_;
}
v_resetjp_171_:
{
lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___y_177_; lean_object* v___x_194_; uint8_t v___x_195_; 
v___x_174_ = lean_nat_mul(v_g_111_, v_dh_112_);
v___x_175_ = lp_mathlib_finProdFinEquiv___redArg(v___x_174_);
v___x_194_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__0);
v___x_195_ = lean_nat_dec_eq(v_fst_169_, v___x_194_);
lean_dec(v_fst_169_);
if (v___x_195_ == 0)
{
lean_object* v___x_196_; 
v___x_196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__1);
v___y_177_ = v___x_196_;
goto v___jp_176_;
}
else
{
lean_object* v___x_197_; 
v___x_197_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2, &lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_gqK___redArg___closed__2);
v___y_177_ = v___x_197_;
goto v___jp_176_;
}
v___jp_176_:
{
lean_object* v___x_178_; lean_object* v_toFun_179_; lean_object* v_toFun_180_; lean_object* v___x_182_; uint8_t v_isShared_183_; uint8_t v_isSharedCheck_192_; 
v___x_178_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_112_);
v_toFun_179_ = lean_ctor_get(v___x_178_, 0);
lean_inc(v_toFun_179_);
lean_dec_ref(v___x_178_);
v_toFun_180_ = lean_ctor_get(v___x_175_, 0);
v_isSharedCheck_192_ = !lean_is_exclusive(v___x_175_);
if (v_isSharedCheck_192_ == 0)
{
lean_object* v_unused_193_; 
v_unused_193_ = lean_ctor_get(v___x_175_, 1);
lean_dec(v_unused_193_);
v___x_182_ = v___x_175_;
v_isShared_183_ = v_isSharedCheck_192_;
goto v_resetjp_181_;
}
else
{
lean_inc(v_toFun_180_);
lean_dec(v___x_175_);
v___x_182_ = lean_box(0);
v_isShared_183_ = v_isSharedCheck_192_;
goto v_resetjp_181_;
}
v_resetjp_181_:
{
lean_object* v___x_185_; 
if (v_isShared_173_ == 0)
{
lean_ctor_set(v___x_172_, 0, v_h0_113_);
v___x_185_ = v___x_172_;
goto v_reusejp_184_;
}
else
{
lean_object* v_reuseFailAlloc_191_; 
v_reuseFailAlloc_191_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_191_, 0, v_h0_113_);
lean_ctor_set(v_reuseFailAlloc_191_, 1, v_snd_170_);
v___x_185_ = v_reuseFailAlloc_191_;
goto v_reusejp_184_;
}
v_reusejp_184_:
{
lean_object* v___x_186_; lean_object* v___x_188_; 
v___x_186_ = lean_apply_1(v_toFun_179_, v___x_185_);
lean_inc(v___y_177_);
if (v_isShared_183_ == 0)
{
lean_ctor_set(v___x_182_, 1, v___x_186_);
lean_ctor_set(v___x_182_, 0, v___y_177_);
v___x_188_ = v___x_182_;
goto v_reusejp_187_;
}
else
{
lean_object* v_reuseFailAlloc_190_; 
v_reuseFailAlloc_190_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_190_, 0, v___y_177_);
lean_ctor_set(v_reuseFailAlloc_190_, 1, v___x_186_);
v___x_188_ = v_reuseFailAlloc_190_;
goto v_reusejp_187_;
}
v_reusejp_187_:
{
lean_object* v___x_189_; 
v___x_189_ = lean_apply_1(v_toFun_180_, v___x_188_);
return v___x_189_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gqSel___boxed(lean_object* v_g_199_, lean_object* v_dh_200_, lean_object* v_h0_201_, lean_object* v_a_202_, lean_object* v_b_203_, lean_object* v_x_204_){
_start:
{
lean_object* v_res_205_; 
v_res_205_ = lp_TensorEngine_TensorEngine_Blocks_gqSel(v_g_199_, v_dh_200_, v_h0_201_, v_a_202_, v_b_203_, v_x_204_);
lean_dec(v_g_199_);
return v_res_205_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter___redArg(lean_object* v_x_206_, lean_object* v_h__1_207_, lean_object* v_h__2_208_, lean_object* v_h__3_209_){
_start:
{
if (lean_obj_tag(v_x_206_) == 0)
{
lean_object* v_val_210_; 
lean_dec(v_h__3_209_);
v_val_210_ = lean_ctor_get(v_x_206_, 0);
lean_inc(v_val_210_);
lean_dec_ref_known(v_x_206_, 1);
if (lean_obj_tag(v_val_210_) == 0)
{
lean_object* v_val_211_; lean_object* v___x_212_; 
lean_dec(v_h__2_208_);
v_val_211_ = lean_ctor_get(v_val_210_, 0);
lean_inc(v_val_211_);
lean_dec_ref_known(v_val_210_, 1);
v___x_212_ = lean_apply_1(v_h__1_207_, v_val_211_);
return v___x_212_;
}
else
{
lean_object* v_val_213_; lean_object* v___x_214_; 
lean_dec(v_h__1_207_);
v_val_213_ = lean_ctor_get(v_val_210_, 0);
lean_inc(v_val_213_);
lean_dec_ref_known(v_val_210_, 1);
v___x_214_ = lean_apply_1(v_h__2_208_, v_val_213_);
return v___x_214_;
}
}
else
{
lean_object* v_val_215_; lean_object* v_fst_216_; lean_object* v_snd_217_; lean_object* v___x_218_; 
lean_dec(v_h__2_208_);
lean_dec(v_h__1_207_);
v_val_215_ = lean_ctor_get(v_x_206_, 0);
lean_inc(v_val_215_);
lean_dec_ref_known(v_x_206_, 1);
v_fst_216_ = lean_ctor_get(v_val_215_, 0);
lean_inc(v_fst_216_);
v_snd_217_ = lean_ctor_get(v_val_215_, 1);
lean_inc(v_snd_217_);
lean_dec(v_val_215_);
v___x_218_ = lean_apply_2(v_h__3_209_, v_fst_216_, v_snd_217_);
return v___x_218_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter(lean_object* v_dh_219_, lean_object* v_motive_220_, lean_object* v_x_221_, lean_object* v_h__1_222_, lean_object* v_h__2_223_, lean_object* v_h__3_224_){
_start:
{
if (lean_obj_tag(v_x_221_) == 0)
{
lean_object* v_val_225_; 
lean_dec(v_h__3_224_);
v_val_225_ = lean_ctor_get(v_x_221_, 0);
lean_inc(v_val_225_);
lean_dec_ref_known(v_x_221_, 1);
if (lean_obj_tag(v_val_225_) == 0)
{
lean_object* v_val_226_; lean_object* v___x_227_; 
lean_dec(v_h__2_223_);
v_val_226_ = lean_ctor_get(v_val_225_, 0);
lean_inc(v_val_226_);
lean_dec_ref_known(v_val_225_, 1);
v___x_227_ = lean_apply_1(v_h__1_222_, v_val_226_);
return v___x_227_;
}
else
{
lean_object* v_val_228_; lean_object* v___x_229_; 
lean_dec(v_h__1_222_);
v_val_228_ = lean_ctor_get(v_val_225_, 0);
lean_inc(v_val_228_);
lean_dec_ref_known(v_val_225_, 1);
v___x_229_ = lean_apply_1(v_h__2_223_, v_val_228_);
return v___x_229_;
}
}
else
{
lean_object* v_val_230_; lean_object* v_fst_231_; lean_object* v_snd_232_; lean_object* v___x_233_; 
lean_dec(v_h__2_223_);
lean_dec(v_h__1_222_);
v_val_230_ = lean_ctor_get(v_x_221_, 0);
lean_inc(v_val_230_);
lean_dec_ref_known(v_x_221_, 1);
v_fst_231_ = lean_ctor_get(v_val_230_, 0);
lean_inc(v_fst_231_);
v_snd_232_ = lean_ctor_get(v_val_230_, 1);
lean_inc(v_snd_232_);
lean_dec(v_val_230_);
v___x_233_ = lean_apply_2(v_h__3_224_, v_fst_231_, v_snd_232_);
return v___x_233_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter___boxed(lean_object* v_dh_234_, lean_object* v_motive_235_, lean_object* v_x_236_, lean_object* v_h__1_237_, lean_object* v_h__2_238_, lean_object* v_h__3_239_){
_start:
{
lean_object* v_res_240_; 
v_res_240_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_GqaG_0__TensorEngine_Blocks_gqSel_match__1_splitter(v_dh_234_, v_motive_235_, v_x_236_, v_h__1_237_, v_h__2_238_, v_h__3_239_);
lean_dec(v_dh_234_);
return v_res_240_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaWit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaG(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaWit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
