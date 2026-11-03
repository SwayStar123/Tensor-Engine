// Lean compiler output
// Module: TensorEngine.Proofs.ActLower.CdfCheck
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
lean_object* l_Rat_add(lean_object*, lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
uint8_t l_Rat_instDecidableLe(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_Rat_pow(lean_object*, lean_object*);
lean_object* l_Rat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Ring_toAddGroupWithOne___redArg(lean_object*);
lean_object* lp_mathlib_DivisionRing_toDivInvMonoid___redArg(lean_object*);
lean_object* lp_mathlib_Ring_toAddCommGroup___redArg(lean_object*);
lean_object* lp_mathlib_SubNegZeroMonoid_toNegZeroClass___redArg(lean_object*);
lean_object* lp_mathlib_instDistribOfSemiring___redArg(lean_object*);
lean_object* lp_mathlib_instMulZeroClassOfSemiring___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfUpper(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfUpper___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_cdfOk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(lean_object* v_inst_1_, lean_object* v_x_2_){
_start:
{
lean_object* v_toRing_3_; lean_object* v___x_4_; lean_object* v_toAddMonoidWithOne_5_; lean_object* v_toNatCast_6_; lean_object* v_toOne_7_; lean_object* v___x_8_; lean_object* v_toDiv_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v_toNeg_12_; lean_object* v_toSemiring_13_; lean_object* v___x_14_; lean_object* v_toMul_15_; lean_object* v_toAdd_16_; lean_object* v_zero_17_; uint8_t v_isZero_18_; 
v_toRing_3_ = lean_ctor_get(v_inst_1_, 0);
lean_inc_ref(v_toRing_3_);
v___x_4_ = lp_mathlib_Ring_toAddGroupWithOne___redArg(v_toRing_3_);
v_toAddMonoidWithOne_5_ = lean_ctor_get(v___x_4_, 1);
lean_inc_ref(v_toAddMonoidWithOne_5_);
lean_dec_ref(v___x_4_);
v_toNatCast_6_ = lean_ctor_get(v_toAddMonoidWithOne_5_, 0);
lean_inc(v_toNatCast_6_);
v_toOne_7_ = lean_ctor_get(v_toAddMonoidWithOne_5_, 2);
lean_inc(v_toOne_7_);
lean_dec_ref(v_toAddMonoidWithOne_5_);
v___x_8_ = lp_mathlib_DivisionRing_toDivInvMonoid___redArg(v_inst_1_);
v_toDiv_9_ = lean_ctor_get(v___x_8_, 2);
lean_inc(v_toDiv_9_);
lean_dec_ref(v___x_8_);
v___x_10_ = lp_mathlib_Ring_toAddCommGroup___redArg(v_toRing_3_);
v___x_11_ = lp_mathlib_SubNegZeroMonoid_toNegZeroClass___redArg(v___x_10_);
lean_dec_ref(v___x_10_);
v_toNeg_12_ = lean_ctor_get(v___x_11_, 1);
lean_inc(v_toNeg_12_);
lean_dec_ref(v___x_11_);
v_toSemiring_13_ = lean_ctor_get(v_toRing_3_, 0);
lean_inc_ref(v_toSemiring_13_);
v___x_14_ = lp_mathlib_instDistribOfSemiring___redArg(v_toSemiring_13_);
v_toMul_15_ = lean_ctor_get(v___x_14_, 0);
lean_inc(v_toMul_15_);
v_toAdd_16_ = lean_ctor_get(v___x_14_, 1);
lean_inc(v_toAdd_16_);
lean_dec_ref(v___x_14_);
v_zero_17_ = lean_unsigned_to_nat(0u);
v_isZero_18_ = lean_nat_dec_eq(v_x_2_, v_zero_17_);
if (v_isZero_18_ == 1)
{
lean_dec(v_toAdd_16_);
lean_dec(v_toMul_15_);
lean_dec(v_toNeg_12_);
lean_dec(v_toDiv_9_);
lean_dec(v_toNatCast_6_);
lean_dec_ref(v_inst_1_);
return v_toOne_7_;
}
else
{
lean_object* v_one_19_; lean_object* v_n_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
v_one_19_ = lean_unsigned_to_nat(1u);
v_n_20_ = lean_nat_sub(v_x_2_, v_one_19_);
v___x_21_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(v_inst_1_, v_n_20_);
v___x_22_ = lean_apply_1(v_toNeg_12_, v___x_21_);
v___x_23_ = lean_unsigned_to_nat(2u);
lean_inc(v_toNatCast_6_);
v___x_24_ = lean_apply_1(v_toNatCast_6_, v___x_23_);
v___x_25_ = lean_apply_1(v_toNatCast_6_, v_n_20_);
v___x_26_ = lean_apply_2(v_toAdd_16_, v___x_25_, v_toOne_7_);
v___x_27_ = lean_apply_2(v_toMul_15_, v___x_24_, v___x_26_);
v___x_28_ = lean_apply_2(v_toDiv_9_, v___x_22_, v___x_27_);
return v___x_28_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg___boxed(lean_object* v_inst_29_, lean_object* v_x_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(v_inst_29_, v_x_30_);
lean_dec(v_x_30_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef(lean_object* v_00_u03b1_32_, lean_object* v_inst_33_, lean_object* v_x_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(v_inst_33_, v_x_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___boxed(lean_object* v_00_u03b1_36_, lean_object* v_inst_37_, lean_object* v_x_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef(v_00_u03b1_36_, v_inst_37_, v_x_38_);
lean_dec(v_x_38_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg(lean_object* v_inst_40_, lean_object* v_q_41_, lean_object* v_x_42_){
_start:
{
lean_object* v_toRing_43_; lean_object* v_toSemiring_44_; lean_object* v___x_45_; lean_object* v_toZero_46_; lean_object* v___x_47_; lean_object* v_toMul_48_; lean_object* v_toAdd_49_; lean_object* v___x_50_; lean_object* v_toMonoid_51_; lean_object* v_toDiv_52_; lean_object* v_toNPow_53_; lean_object* v___x_54_; lean_object* v_toAddMonoidWithOne_55_; lean_object* v_toNatCast_56_; lean_object* v_toOne_57_; lean_object* v_zero_58_; uint8_t v_isZero_59_; 
v_toRing_43_ = lean_ctor_get(v_inst_40_, 0);
v_toSemiring_44_ = lean_ctor_get(v_toRing_43_, 0);
lean_inc_ref_n(v_toSemiring_44_, 2);
v___x_45_ = lp_mathlib_instMulZeroClassOfSemiring___redArg(v_toSemiring_44_);
v_toZero_46_ = lean_ctor_get(v___x_45_, 1);
lean_inc(v_toZero_46_);
lean_dec_ref(v___x_45_);
v___x_47_ = lp_mathlib_instDistribOfSemiring___redArg(v_toSemiring_44_);
v_toMul_48_ = lean_ctor_get(v___x_47_, 0);
lean_inc(v_toMul_48_);
v_toAdd_49_ = lean_ctor_get(v___x_47_, 1);
lean_inc(v_toAdd_49_);
lean_dec_ref(v___x_47_);
v___x_50_ = lp_mathlib_DivisionRing_toDivInvMonoid___redArg(v_inst_40_);
v_toMonoid_51_ = lean_ctor_get(v_toSemiring_44_, 1);
v_toDiv_52_ = lean_ctor_get(v___x_50_, 2);
lean_inc(v_toDiv_52_);
lean_dec_ref(v___x_50_);
v_toNPow_53_ = lean_ctor_get(v_toMonoid_51_, 2);
lean_inc(v_toNPow_53_);
lean_inc_ref(v_toRing_43_);
v___x_54_ = lp_mathlib_Ring_toAddGroupWithOne___redArg(v_toRing_43_);
v_toAddMonoidWithOne_55_ = lean_ctor_get(v___x_54_, 1);
lean_inc_ref(v_toAddMonoidWithOne_55_);
lean_dec_ref(v___x_54_);
v_toNatCast_56_ = lean_ctor_get(v_toAddMonoidWithOne_55_, 0);
lean_inc(v_toNatCast_56_);
v_toOne_57_ = lean_ctor_get(v_toAddMonoidWithOne_55_, 2);
lean_inc(v_toOne_57_);
lean_dec_ref(v_toAddMonoidWithOne_55_);
v_zero_58_ = lean_unsigned_to_nat(0u);
v_isZero_59_ = lean_nat_dec_eq(v_x_42_, v_zero_58_);
if (v_isZero_59_ == 1)
{
lean_dec(v_toOne_57_);
lean_dec(v_toNatCast_56_);
lean_dec(v_toNPow_53_);
lean_dec(v_toDiv_52_);
lean_dec(v_toAdd_49_);
lean_dec(v_toMul_48_);
lean_dec(v_q_41_);
lean_dec_ref(v_inst_40_);
return v_toZero_46_;
}
else
{
lean_object* v_one_60_; lean_object* v_n_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
lean_dec(v_toZero_46_);
v_one_60_ = lean_unsigned_to_nat(1u);
v_n_61_ = lean_nat_sub(v_x_42_, v_one_60_);
lean_inc(v_q_41_);
lean_inc_ref(v_inst_40_);
v___x_62_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg(v_inst_40_, v_q_41_, v_n_61_);
v___x_63_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___redArg(v_inst_40_, v_n_61_);
v___x_64_ = lean_unsigned_to_nat(2u);
v___x_65_ = lean_nat_mul(v___x_64_, v_n_61_);
v___x_66_ = lean_nat_add(v___x_65_, v_one_60_);
lean_dec(v___x_65_);
v___x_67_ = lean_apply_2(v_toNPow_53_, v___x_66_, v_q_41_);
lean_inc(v_toMul_48_);
v___x_68_ = lean_apply_2(v_toMul_48_, v___x_63_, v___x_67_);
lean_inc(v_toNatCast_56_);
v___x_69_ = lean_apply_1(v_toNatCast_56_, v___x_64_);
v___x_70_ = lean_apply_1(v_toNatCast_56_, v_n_61_);
v___x_71_ = lean_apply_2(v_toMul_48_, v___x_69_, v___x_70_);
lean_inc(v_toAdd_49_);
v___x_72_ = lean_apply_2(v_toAdd_49_, v___x_71_, v_toOne_57_);
v___x_73_ = lean_apply_2(v_toDiv_52_, v___x_68_, v___x_72_);
v___x_74_ = lean_apply_2(v_toAdd_49_, v___x_62_, v___x_73_);
return v___x_74_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg___boxed(lean_object* v_inst_75_, lean_object* v_q_76_, lean_object* v_x_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg(v_inst_75_, v_q_76_, v_x_77_);
lean_dec(v_x_77_);
return v_res_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries(lean_object* v_00_u03b1_79_, lean_object* v_inst_80_, lean_object* v_q_81_, lean_object* v_x_82_){
_start:
{
lean_object* v___x_83_; 
v___x_83_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___redArg(v_inst_80_, v_q_81_, v_x_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___boxed(lean_object* v_00_u03b1_84_, lean_object* v_inst_85_, lean_object* v_q_86_, lean_object* v_x_87_){
_start:
{
lean_object* v_res_88_; 
v_res_88_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries(v_00_u03b1_84_, v_inst_85_, v_q_86_, v_x_87_);
lean_dec(v_x_87_);
return v_res_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = lean_cstr_to_nat("2506628274631");
v___x_90_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_89_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = lean_cstr_to_nat("1000000000000");
v___x_92_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_91_);
return v___x_92_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2(void){
_start:
{
lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1);
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__0);
v___x_95_ = l_Rat_div(v___x_94_, v___x_93_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo(void){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__2);
return v___x_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0(void){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_97_ = lean_cstr_to_nat("2506628274632");
v___x_98_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_97_);
return v___x_98_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo___closed__1);
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__0);
v___x_101_ = l_Rat_div(v___x_100_, v___x_99_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi(void){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1, &lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi___closed__1);
return v___x_102_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0(void){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_103_ = lean_unsigned_to_nat(1u);
v___x_104_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_103_);
return v___x_104_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1(void){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_105_ = lean_unsigned_to_nat(2u);
v___x_106_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v___x_105_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0(lean_object* v_x_107_){
_start:
{
lean_object* v_zero_108_; uint8_t v_isZero_109_; 
v_zero_108_ = lean_unsigned_to_nat(0u);
v_isZero_109_ = lean_nat_dec_eq(v_x_107_, v_zero_108_);
if (v_isZero_109_ == 1)
{
lean_object* v___x_110_; 
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0);
return v___x_110_;
}
else
{
lean_object* v_one_111_; lean_object* v_n_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; lean_object* v___x_120_; 
v_one_111_ = lean_unsigned_to_nat(1u);
v_n_112_ = lean_nat_sub(v_x_107_, v_one_111_);
v___x_113_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0(v_n_112_);
v___x_114_ = l_Rat_neg(v___x_113_);
v___x_115_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1);
v___x_116_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_n_112_);
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0);
v___x_118_ = l_Rat_add(v___x_116_, v___x_117_);
v___x_119_ = l_Rat_mul(v___x_115_, v___x_118_);
v___x_120_ = l_Rat_div(v___x_114_, v___x_119_);
lean_dec_ref(v___x_114_);
return v___x_120_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___boxed(lean_object* v_x_121_){
_start:
{
lean_object* v_res_122_; 
v_res_122_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0(v_x_121_);
lean_dec(v_x_121_);
return v_res_122_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0(void){
_start:
{
lean_object* v_zero_123_; lean_object* v___x_124_; 
v_zero_123_ = lean_unsigned_to_nat(0u);
v___x_124_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v_zero_123_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(lean_object* v_q_125_, lean_object* v_x_126_){
_start:
{
lean_object* v_zero_127_; uint8_t v_isZero_128_; 
v_zero_127_ = lean_unsigned_to_nat(0u);
v_isZero_128_ = lean_nat_dec_eq(v_x_126_, v_zero_127_);
if (v_isZero_128_ == 1)
{
lean_object* v___x_129_; 
lean_dec_ref(v_q_125_);
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0);
return v___x_129_;
}
else
{
lean_object* v_one_130_; lean_object* v_n_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v_one_130_ = lean_unsigned_to_nat(1u);
v_n_131_ = lean_nat_sub(v_x_126_, v_one_130_);
lean_inc_ref(v_q_125_);
v___x_132_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v_q_125_, v_n_131_);
v___x_133_ = lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0(v_n_131_);
v___x_134_ = lean_unsigned_to_nat(2u);
v___x_135_ = lean_nat_mul(v___x_134_, v_n_131_);
v___x_136_ = lean_nat_add(v___x_135_, v_one_130_);
lean_dec(v___x_135_);
v___x_137_ = l_Rat_pow(v_q_125_, v___x_136_);
lean_dec(v___x_136_);
v___x_138_ = l_Rat_mul(v___x_133_, v___x_137_);
lean_dec_ref(v___x_133_);
v___x_139_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__1);
v___x_140_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_n_131_);
v___x_141_ = l_Rat_mul(v___x_139_, v___x_140_);
v___x_142_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0);
v___x_143_ = l_Rat_add(v___x_141_, v___x_142_);
v___x_144_ = l_Rat_div(v___x_138_, v___x_143_);
lean_dec_ref(v___x_138_);
v___x_145_ = l_Rat_add(v___x_132_, v___x_144_);
return v___x_145_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___boxed(lean_object* v_q_146_, lean_object* v_x_147_){
_start:
{
lean_object* v_res_148_; 
v_res_148_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v_q_146_, v_x_147_);
lean_dec(v_x_147_);
return v_res_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; 
v___x_149_ = lean_unsigned_to_nat(2u);
v___x_150_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_149_);
return v___x_150_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1(void){
_start:
{
lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_151_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__0);
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfCoef___at___00TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0_spec__0___closed__0);
v___x_153_ = l_Rat_div(v___x_152_, v___x_151_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower(lean_object* v_m_154_, lean_object* v_q_155_){
_start:
{
lean_object* v___x_156_; uint8_t v___x_157_; 
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0);
lean_inc_ref(v_q_155_);
v___x_157_ = l_Rat_instDecidableLe(v___x_156_, v_q_155_);
if (v___x_157_ == 0)
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; 
v___x_158_ = lean_unsigned_to_nat(1u);
v___x_159_ = lean_unsigned_to_nat(2u);
v___x_160_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1);
v___x_161_ = l_Rat_neg(v_q_155_);
v___x_162_ = lean_nat_mul(v___x_159_, v_m_154_);
v___x_163_ = lean_nat_add(v___x_162_, v___x_158_);
lean_dec(v___x_162_);
v___x_164_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v___x_161_, v___x_163_);
lean_dec(v___x_163_);
v___x_165_ = lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo;
v___x_166_ = l_Rat_div(v___x_164_, v___x_165_);
lean_dec_ref(v___x_164_);
v___x_167_ = l_Rat_sub(v___x_160_, v___x_166_);
return v___x_167_;
}
else
{
lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___y_171_; lean_object* v___x_175_; lean_object* v___x_176_; uint8_t v___x_177_; 
v___x_168_ = lean_unsigned_to_nat(2u);
v___x_169_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1);
v___x_175_ = lean_nat_mul(v___x_168_, v_m_154_);
v___x_176_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v_q_155_, v___x_175_);
lean_dec(v___x_175_);
lean_inc_ref(v___x_176_);
v___x_177_ = l_Rat_instDecidableLe(v___x_176_, v___x_156_);
if (v___x_177_ == 0)
{
v___y_171_ = v___x_176_;
goto v___jp_170_;
}
else
{
lean_dec_ref(v___x_176_);
v___y_171_ = v___x_156_;
goto v___jp_170_;
}
v___jp_170_:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi;
v___x_173_ = l_Rat_div(v___y_171_, v___x_172_);
lean_dec_ref(v___y_171_);
v___x_174_ = l_Rat_add(v___x_169_, v___x_173_);
return v___x_174_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfLower___boxed(lean_object* v_m_178_, lean_object* v_q_179_){
_start:
{
lean_object* v_res_180_; 
v_res_180_ = lp_TensorEngine_TensorEngine_ActLower_cdfLower(v_m_178_, v_q_179_);
lean_dec(v_m_178_);
return v_res_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfUpper(lean_object* v_m_181_, lean_object* v_q_182_){
_start:
{
lean_object* v___x_183_; uint8_t v___x_184_; 
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0, &lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0___closed__0);
lean_inc_ref(v_q_182_);
v___x_184_ = l_Rat_instDecidableLe(v___x_183_, v_q_182_);
if (v___x_184_ == 0)
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___y_188_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; uint8_t v___x_195_; 
v___x_185_ = lean_unsigned_to_nat(2u);
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1);
v___x_192_ = l_Rat_neg(v_q_182_);
v___x_193_ = lean_nat_mul(v___x_185_, v_m_181_);
v___x_194_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v___x_192_, v___x_193_);
lean_dec(v___x_193_);
lean_inc_ref(v___x_194_);
v___x_195_ = l_Rat_instDecidableLe(v___x_194_, v___x_183_);
if (v___x_195_ == 0)
{
v___y_188_ = v___x_194_;
goto v___jp_187_;
}
else
{
lean_dec_ref(v___x_194_);
v___y_188_ = v___x_183_;
goto v___jp_187_;
}
v___jp_187_:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_189_ = lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi;
v___x_190_ = l_Rat_div(v___y_188_, v___x_189_);
lean_dec_ref(v___y_188_);
v___x_191_ = l_Rat_sub(v___x_186_, v___x_190_);
return v___x_191_;
}
}
else
{
lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; 
v___x_196_ = lean_unsigned_to_nat(1u);
v___x_197_ = lean_unsigned_to_nat(2u);
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1, &lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_cdfLower___closed__1);
v___x_199_ = lean_nat_mul(v___x_197_, v_m_181_);
v___x_200_ = lean_nat_add(v___x_199_, v___x_196_);
lean_dec(v___x_199_);
v___x_201_ = lp_TensorEngine_TensorEngine_ActLower_cdfSeries___at___00TensorEngine_ActLower_cdfLower_spec__0(v_q_182_, v___x_200_);
lean_dec(v___x_200_);
v___x_202_ = lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo;
v___x_203_ = l_Rat_div(v___x_201_, v___x_202_);
lean_dec_ref(v___x_201_);
v___x_204_ = l_Rat_add(v___x_198_, v___x_203_);
return v___x_204_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfUpper___boxed(lean_object* v_m_205_, lean_object* v_q_206_){
_start:
{
lean_object* v_res_207_; 
v_res_207_ = lp_TensorEngine_TensorEngine_ActLower_cdfUpper(v_m_205_, v_q_206_);
lean_dec(v_m_205_);
return v_res_207_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_cdfOk(lean_object* v_m_208_, lean_object* v_a_209_, lean_object* v_b_210_, lean_object* v_lo_211_, lean_object* v_hi_212_){
_start:
{
uint8_t v___y_214_; uint8_t v___x_217_; 
lean_inc_ref(v_b_210_);
lean_inc_ref(v_a_209_);
v___x_217_ = l_Rat_instDecidableLe(v_a_209_, v_b_210_);
if (v___x_217_ == 0)
{
lean_dec_ref(v_lo_211_);
lean_dec_ref(v_a_209_);
v___y_214_ = v___x_217_;
goto v___jp_213_;
}
else
{
lean_object* v___x_218_; uint8_t v___x_219_; 
v___x_218_ = lp_TensorEngine_TensorEngine_ActLower_cdfLower(v_m_208_, v_a_209_);
v___x_219_ = l_Rat_instDecidableLe(v_lo_211_, v___x_218_);
v___y_214_ = v___x_219_;
goto v___jp_213_;
}
v___jp_213_:
{
if (v___y_214_ == 0)
{
lean_dec_ref(v_hi_212_);
lean_dec_ref(v_b_210_);
return v___y_214_;
}
else
{
lean_object* v___x_215_; uint8_t v___x_216_; 
v___x_215_ = lp_TensorEngine_TensorEngine_ActLower_cdfUpper(v_m_208_, v_b_210_);
v___x_216_ = l_Rat_instDecidableLe(v___x_215_, v_hi_212_);
return v___x_216_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_cdfOk___boxed(lean_object* v_m_220_, lean_object* v_a_221_, lean_object* v_b_222_, lean_object* v_lo_223_, lean_object* v_hi_224_){
_start:
{
uint8_t v_res_225_; lean_object* v_r_226_; 
v_res_225_ = lp_TensorEngine_TensorEngine_ActLower_cdfOk(v_m_220_, v_a_221_, v_b_222_, v_lo_223_, v_hi_224_);
lean_dec(v_m_220_);
v_r_226_ = lean_box(v_res_225_);
return v_r_226_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_CdfCheck(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo = _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo();
lean_mark_persistent(lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiLo);
lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi = _init_lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi();
lean_mark_persistent(lp_TensorEngine_TensorEngine_ActLower_sqrtTwoPiHi);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
