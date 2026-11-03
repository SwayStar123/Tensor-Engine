// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TrainAll
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.TrainExec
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aNZ(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aNZ___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aZB(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aZB___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aK(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aK___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMatN(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMatN___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_aTr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aTr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ak(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ak___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_av(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_av___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_au(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_au___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aN(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aN___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ra(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ra___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iR(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iR___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zB___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zC(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zC___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aNZ(lean_object* v_S_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mul(v_S_1_, v_S_1_);
v___x_4_ = lean_nat_mul(v___x_2_, v___x_3_);
lean_dec(v___x_3_);
v___x_5_ = lean_nat_add(v_S_1_, v___x_4_);
lean_dec(v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aNZ___boxed(lean_object* v_S_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Blocks_aNZ(v_S_6_);
lean_dec(v_S_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aZB(lean_object* v_S_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v___x_9_ = lean_unsigned_to_nat(6u);
v___x_10_ = lean_nat_mul(v___x_9_, v_S_8_);
v___x_11_ = lean_unsigned_to_nat(2u);
v___x_12_ = lean_nat_add(v___x_10_, v___x_11_);
lean_dec(v___x_10_);
v___x_13_ = lean_nat_mul(v_S_8_, v_S_8_);
v___x_14_ = lean_nat_mul(v___x_11_, v___x_13_);
lean_dec(v___x_13_);
v___x_15_ = lean_nat_add(v_S_8_, v___x_14_);
lean_dec(v___x_14_);
v___x_16_ = lean_nat_add(v___x_12_, v___x_15_);
lean_dec(v___x_15_);
lean_dec(v___x_12_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aZB___boxed(lean_object* v_S_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Blocks_aZB(v_S_17_);
lean_dec(v_S_17_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aK(lean_object* v_S_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_20_ = lean_unsigned_to_nat(6u);
v___x_21_ = lean_nat_mul(v___x_20_, v_S_19_);
v___x_22_ = lean_unsigned_to_nat(2u);
v___x_23_ = lean_nat_add(v___x_21_, v___x_22_);
lean_dec(v___x_21_);
v___x_24_ = lean_nat_mul(v_S_19_, v_S_19_);
v___x_25_ = lean_nat_mul(v___x_22_, v___x_24_);
lean_dec(v___x_24_);
v___x_26_ = lean_nat_add(v_S_19_, v___x_25_);
lean_dec(v___x_25_);
v___x_27_ = lean_nat_add(v___x_23_, v___x_26_);
lean_dec(v___x_23_);
v___x_28_ = lean_unsigned_to_nat(3u);
v___x_29_ = lean_nat_mul(v___x_28_, v___x_26_);
lean_dec(v___x_26_);
v___x_30_ = lean_nat_add(v___x_27_, v___x_29_);
lean_dec(v___x_29_);
lean_dec(v___x_27_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aK___boxed(lean_object* v_S_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Blocks_aK(v_S_31_);
lean_dec(v_S_31_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMatN(lean_object* v_S_33_, lean_object* v_k_34_){
_start:
{
uint8_t v___x_35_; 
v___x_35_ = lean_nat_dec_lt(v_k_34_, v_S_33_);
if (v___x_35_ == 0)
{
uint8_t v___x_36_; 
v___x_36_ = lean_nat_dec_eq(v_k_34_, v_S_33_);
if (v___x_36_ == 0)
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; uint8_t v___x_41_; 
v___x_37_ = lean_unsigned_to_nat(2u);
v___x_38_ = lean_nat_mul(v___x_37_, v_S_33_);
v___x_39_ = lean_unsigned_to_nat(1u);
v___x_40_ = lean_nat_add(v___x_38_, v___x_39_);
lean_dec(v___x_38_);
v___x_41_ = lean_nat_dec_lt(v_k_34_, v___x_40_);
lean_dec(v___x_40_);
if (v___x_41_ == 0)
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; uint8_t v___x_45_; 
v___x_42_ = lean_unsigned_to_nat(3u);
v___x_43_ = lean_nat_mul(v___x_42_, v_S_33_);
v___x_44_ = lean_nat_add(v___x_43_, v___x_39_);
lean_dec(v___x_43_);
v___x_45_ = lean_nat_dec_lt(v_k_34_, v___x_44_);
lean_dec(v___x_44_);
if (v___x_45_ == 0)
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; uint8_t v___x_49_; 
v___x_46_ = lean_unsigned_to_nat(4u);
v___x_47_ = lean_nat_mul(v___x_46_, v_S_33_);
v___x_48_ = lean_nat_add(v___x_47_, v___x_39_);
lean_dec(v___x_47_);
v___x_49_ = lean_nat_dec_lt(v_k_34_, v___x_48_);
lean_dec(v___x_48_);
if (v___x_49_ == 0)
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; uint8_t v___x_53_; 
v___x_50_ = lean_unsigned_to_nat(6u);
v___x_51_ = lean_nat_mul(v___x_50_, v_S_33_);
v___x_52_ = lean_nat_add(v___x_51_, v___x_37_);
lean_dec(v___x_51_);
v___x_53_ = lean_nat_dec_lt(v_k_34_, v___x_52_);
lean_dec(v___x_52_);
if (v___x_53_ == 0)
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; uint8_t v___x_57_; 
v___x_54_ = lean_unsigned_to_nat(7u);
v___x_55_ = lean_nat_mul(v___x_54_, v_S_33_);
v___x_56_ = lean_nat_add(v___x_55_, v___x_37_);
lean_dec(v___x_55_);
v___x_57_ = lean_nat_dec_lt(v_k_34_, v___x_56_);
if (v___x_57_ == 0)
{
lean_object* v___x_58_; lean_object* v___x_59_; uint8_t v___x_60_; 
v___x_58_ = lean_nat_mul(v_S_33_, v_S_33_);
v___x_59_ = lean_nat_add(v___x_56_, v___x_58_);
v___x_60_ = lean_nat_dec_lt(v_k_34_, v___x_59_);
lean_dec(v___x_59_);
if (v___x_60_ == 0)
{
lean_object* v___x_61_; lean_object* v___x_62_; uint8_t v___x_63_; 
v___x_61_ = lean_nat_mul(v___x_37_, v___x_58_);
v___x_62_ = lean_nat_add(v___x_56_, v___x_61_);
lean_dec(v___x_61_);
lean_dec(v___x_56_);
v___x_63_ = lean_nat_dec_lt(v_k_34_, v___x_62_);
lean_dec(v___x_62_);
if (v___x_63_ == 0)
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; uint8_t v___x_69_; 
v___x_64_ = lean_unsigned_to_nat(8u);
v___x_65_ = lean_nat_mul(v___x_64_, v_S_33_);
v___x_66_ = lean_nat_add(v___x_65_, v___x_37_);
lean_dec(v___x_65_);
v___x_67_ = lean_nat_mul(v___x_46_, v___x_58_);
v___x_68_ = lean_nat_add(v___x_66_, v___x_67_);
lean_dec(v___x_67_);
lean_dec(v___x_66_);
v___x_69_ = lean_nat_dec_lt(v_k_34_, v___x_68_);
lean_dec(v___x_68_);
if (v___x_69_ == 0)
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; uint8_t v___x_75_; 
v___x_70_ = lean_unsigned_to_nat(9u);
v___x_71_ = lean_nat_mul(v___x_70_, v_S_33_);
v___x_72_ = lean_nat_add(v___x_71_, v___x_37_);
lean_dec(v___x_71_);
v___x_73_ = lean_nat_mul(v___x_50_, v___x_58_);
lean_dec(v___x_58_);
v___x_74_ = lean_nat_add(v___x_72_, v___x_73_);
lean_dec(v___x_73_);
lean_dec(v___x_72_);
v___x_75_ = lean_nat_dec_lt(v_k_34_, v___x_74_);
lean_dec(v___x_74_);
if (v___x_75_ == 0)
{
lean_object* v___x_76_; 
v___x_76_ = lean_nat_add(v_S_33_, v___x_42_);
return v___x_76_;
}
else
{
lean_object* v___x_77_; 
v___x_77_ = lean_nat_add(v_S_33_, v___x_37_);
return v___x_77_;
}
}
else
{
lean_object* v___x_78_; 
lean_dec(v___x_58_);
v___x_78_ = lean_nat_add(v_S_33_, v___x_39_);
return v___x_78_;
}
}
else
{
lean_object* v___x_79_; 
lean_dec(v___x_58_);
v___x_79_ = lean_nat_add(v_S_33_, v___x_42_);
return v___x_79_;
}
}
else
{
lean_object* v___x_80_; 
lean_dec(v___x_58_);
lean_dec(v___x_56_);
v___x_80_ = lean_nat_add(v_S_33_, v___x_37_);
return v___x_80_;
}
}
else
{
lean_object* v___x_81_; 
lean_dec(v___x_56_);
v___x_81_ = lean_nat_add(v_S_33_, v___x_39_);
return v___x_81_;
}
}
else
{
lean_object* v___x_82_; 
v___x_82_ = lean_nat_add(v_S_33_, v___x_46_);
return v___x_82_;
}
}
else
{
lean_object* v___x_83_; 
v___x_83_ = lean_nat_add(v_S_33_, v___x_42_);
return v___x_83_;
}
}
else
{
lean_object* v___x_84_; 
v___x_84_ = lean_nat_add(v_S_33_, v___x_37_);
return v___x_84_;
}
}
else
{
lean_object* v___x_85_; 
v___x_85_ = lean_nat_add(v_S_33_, v___x_39_);
return v___x_85_;
}
}
else
{
lean_inc(v_S_33_);
return v_S_33_;
}
}
else
{
lean_inc(v_k_34_);
return v_k_34_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMatN___boxed(lean_object* v_S_86_, lean_object* v_k_87_){
_start:
{
lean_object* v_res_88_; 
v_res_88_ = lp_TensorEngine_TensorEngine_Blocks_aMatN(v_S_86_, v_k_87_);
lean_dec(v_k_87_);
lean_dec(v_S_86_);
return v_res_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMat(lean_object* v_S_89_, lean_object* v_k_90_){
_start:
{
lean_object* v___x_91_; 
v___x_91_ = lp_TensorEngine_TensorEngine_Blocks_aMatN(v_S_89_, v_k_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aMat___boxed(lean_object* v_S_92_, lean_object* v_k_93_){
_start:
{
lean_object* v_res_94_; 
v_res_94_ = lp_TensorEngine_TensorEngine_Blocks_aMat(v_S_92_, v_k_93_);
lean_dec(v_k_93_);
lean_dec(v_S_92_);
return v_res_94_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_aTr(lean_object* v_S_95_, lean_object* v_k_96_){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; uint8_t v___x_101_; 
v___x_97_ = lean_unsigned_to_nat(4u);
v___x_98_ = lean_nat_mul(v___x_97_, v_S_95_);
v___x_99_ = lean_unsigned_to_nat(1u);
v___x_100_ = lean_nat_add(v___x_98_, v___x_99_);
lean_dec(v___x_98_);
v___x_101_ = lean_nat_dec_eq(v_k_96_, v___x_100_);
lean_dec(v___x_100_);
if (v___x_101_ == 0)
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; uint8_t v___x_106_; 
v___x_102_ = lean_unsigned_to_nat(5u);
v___x_103_ = lean_nat_mul(v___x_102_, v_S_95_);
v___x_104_ = lean_unsigned_to_nat(2u);
v___x_105_ = lean_nat_add(v___x_103_, v___x_104_);
lean_dec(v___x_103_);
v___x_106_ = lean_nat_dec_le(v___x_105_, v_k_96_);
lean_dec(v___x_105_);
if (v___x_106_ == 0)
{
return v___x_106_;
}
else
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; uint8_t v___x_114_; 
v___x_107_ = lean_unsigned_to_nat(6u);
v___x_108_ = lean_nat_mul(v___x_107_, v_S_95_);
v___x_109_ = lean_nat_add(v___x_108_, v___x_104_);
lean_dec(v___x_108_);
v___x_110_ = lean_nat_mul(v_S_95_, v_S_95_);
v___x_111_ = lean_nat_mul(v___x_104_, v___x_110_);
lean_dec(v___x_110_);
v___x_112_ = lean_nat_add(v_S_95_, v___x_111_);
lean_dec(v___x_111_);
v___x_113_ = lean_nat_add(v___x_109_, v___x_112_);
lean_dec(v___x_112_);
lean_dec(v___x_109_);
v___x_114_ = lean_nat_dec_lt(v_k_96_, v___x_113_);
lean_dec(v___x_113_);
return v___x_114_;
}
}
else
{
return v___x_101_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aTr___boxed(lean_object* v_S_115_, lean_object* v_k_116_){
_start:
{
uint8_t v_res_117_; lean_object* v_r_118_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Blocks_aTr(v_S_115_, v_k_116_);
lean_dec(v_k_116_);
lean_dec(v_S_115_);
v_r_118_ = lean_box(v_res_117_);
return v_r_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aq(lean_object* v_k_119_, lean_object* v_S_120_, lean_object* v_dh_121_, lean_object* v_u_122_, lean_object* v_p_123_, lean_object* v_c_124_){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; 
v___x_125_ = lean_unsigned_to_nat(1u);
v___x_126_ = lean_nat_add(v_S_120_, v___x_125_);
v___x_127_ = lean_nat_add(v___x_126_, v_p_123_);
lean_dec(v___x_126_);
v___x_128_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_121_, v_k_119_, v_u_122_, v___x_127_, v_c_124_);
return v___x_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aq___boxed(lean_object* v_k_129_, lean_object* v_S_130_, lean_object* v_dh_131_, lean_object* v_u_132_, lean_object* v_p_133_, lean_object* v_c_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Blocks_aq(v_k_129_, v_S_130_, v_dh_131_, v_u_132_, v_p_133_, v_c_134_);
lean_dec(v_p_133_);
lean_dec(v_dh_131_);
lean_dec(v_S_130_);
lean_dec(v_k_129_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ak(lean_object* v_k_136_, lean_object* v_S_137_, lean_object* v_dh_138_, lean_object* v_u_139_, lean_object* v_p_140_, lean_object* v_c_141_){
_start:
{
lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v___x_142_ = lean_unsigned_to_nat(2u);
v___x_143_ = lean_nat_mul(v___x_142_, v_S_137_);
v___x_144_ = lean_unsigned_to_nat(1u);
v___x_145_ = lean_nat_add(v___x_143_, v___x_144_);
lean_dec(v___x_143_);
v___x_146_ = lean_nat_add(v___x_145_, v_p_140_);
lean_dec(v___x_145_);
v___x_147_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_138_, v_k_136_, v_u_139_, v___x_146_, v_c_141_);
return v___x_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ak___boxed(lean_object* v_k_148_, lean_object* v_S_149_, lean_object* v_dh_150_, lean_object* v_u_151_, lean_object* v_p_152_, lean_object* v_c_153_){
_start:
{
lean_object* v_res_154_; 
v_res_154_ = lp_TensorEngine_TensorEngine_Blocks_ak(v_k_148_, v_S_149_, v_dh_150_, v_u_151_, v_p_152_, v_c_153_);
lean_dec(v_p_152_);
lean_dec(v_dh_150_);
lean_dec(v_S_149_);
lean_dec(v_k_148_);
return v_res_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_av(lean_object* v_k_155_, lean_object* v_S_156_, lean_object* v_dh_157_, lean_object* v_u_158_, lean_object* v_p_159_, lean_object* v_c_160_){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_161_ = lean_unsigned_to_nat(3u);
v___x_162_ = lean_nat_mul(v___x_161_, v_S_156_);
v___x_163_ = lean_unsigned_to_nat(1u);
v___x_164_ = lean_nat_add(v___x_162_, v___x_163_);
lean_dec(v___x_162_);
v___x_165_ = lean_nat_add(v___x_164_, v_p_159_);
lean_dec(v___x_164_);
v___x_166_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_157_, v_k_155_, v_u_158_, v___x_165_, v_c_160_);
return v___x_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_av___boxed(lean_object* v_k_167_, lean_object* v_S_168_, lean_object* v_dh_169_, lean_object* v_u_170_, lean_object* v_p_171_, lean_object* v_c_172_){
_start:
{
lean_object* v_res_173_; 
v_res_173_ = lp_TensorEngine_TensorEngine_Blocks_av(v_k_167_, v_S_168_, v_dh_169_, v_u_170_, v_p_171_, v_c_172_);
lean_dec(v_p_171_);
lean_dec(v_dh_169_);
lean_dec(v_S_168_);
lean_dec(v_k_167_);
return v_res_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_au(lean_object* v_k_174_, lean_object* v_S_175_, lean_object* v_dh_176_, lean_object* v_u_177_, lean_object* v_c_178_){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v___x_179_ = lean_unsigned_to_nat(4u);
v___x_180_ = lean_nat_mul(v___x_179_, v_S_175_);
v___x_181_ = lean_unsigned_to_nat(1u);
v___x_182_ = lean_nat_add(v___x_180_, v___x_181_);
lean_dec(v___x_180_);
v___x_183_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_176_, v_k_174_, v_u_177_, v___x_182_, v_c_178_);
return v___x_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_au___boxed(lean_object* v_k_184_, lean_object* v_S_185_, lean_object* v_dh_186_, lean_object* v_u_187_, lean_object* v_c_188_){
_start:
{
lean_object* v_res_189_; 
v_res_189_ = lp_TensorEngine_TensorEngine_Blocks_au(v_k_184_, v_S_185_, v_dh_186_, v_u_187_, v_c_188_);
lean_dec(v_dh_186_);
lean_dec(v_S_185_);
lean_dec(v_k_184_);
return v_res_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aN(lean_object* v_S_190_){
_start:
{
lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_191_ = lean_nat_mul(v_S_190_, v_S_190_);
v___x_192_ = lean_nat_add(v_S_190_, v___x_191_);
v___x_193_ = lean_unsigned_to_nat(1u);
v___x_194_ = lean_nat_add(v___x_192_, v___x_193_);
lean_dec(v___x_192_);
v___x_195_ = lean_nat_add(v___x_194_, v___x_191_);
lean_dec(v___x_191_);
lean_dec(v___x_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aN___boxed(lean_object* v_S_196_){
_start:
{
lean_object* v_res_197_; 
v_res_197_ = lp_TensorEngine_TensorEngine_Blocks_aN(v_S_196_);
lean_dec(v_S_196_);
return v_res_197_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ra(lean_object* v_S_198_, lean_object* v_dh_199_, lean_object* v_v_200_, lean_object* v_t_201_, lean_object* v_c_202_){
_start:
{
lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___x_210_; lean_object* v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; uint8_t v___x_214_; 
v___x_203_ = lean_unsigned_to_nat(6u);
v___x_204_ = lean_nat_mul(v___x_203_, v_S_198_);
v___x_205_ = lean_unsigned_to_nat(2u);
v___x_206_ = lean_nat_add(v___x_204_, v___x_205_);
lean_dec(v___x_204_);
v___x_207_ = lean_nat_mul(v_S_198_, v_S_198_);
v___x_208_ = lean_nat_mul(v___x_205_, v___x_207_);
v___x_209_ = lean_nat_add(v_S_198_, v___x_208_);
lean_dec(v___x_208_);
v___x_210_ = lean_nat_add(v___x_206_, v___x_209_);
lean_dec(v___x_206_);
v___x_211_ = lean_unsigned_to_nat(3u);
v___x_212_ = lean_nat_mul(v___x_211_, v___x_209_);
lean_dec(v___x_209_);
v___x_213_ = lean_nat_add(v___x_210_, v___x_212_);
lean_dec(v___x_212_);
lean_dec(v___x_210_);
v___x_214_ = lean_nat_dec_lt(v_t_201_, v___x_213_);
lean_dec(v___x_213_);
if (v___x_214_ == 0)
{
lean_object* v___x_215_; 
lean_dec(v___x_207_);
lean_dec(v_c_202_);
lean_dec(v_t_201_);
lean_dec(v_v_200_);
lean_dec(v_dh_199_);
v___x_215_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_215_;
}
else
{
uint8_t v___x_216_; 
v___x_216_ = lean_nat_dec_lt(v_c_202_, v_dh_199_);
if (v___x_216_ == 0)
{
lean_object* v___x_217_; 
lean_dec(v___x_207_);
lean_dec(v_c_202_);
lean_dec(v_t_201_);
lean_dec(v_v_200_);
lean_dec(v_dh_199_);
v___x_217_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_217_;
}
else
{
lean_object* v___x_218_; lean_object* v_toFun_219_; lean_object* v___x_221_; uint8_t v_isShared_222_; uint8_t v_isSharedCheck_233_; 
v___x_218_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_199_);
v_toFun_219_ = lean_ctor_get(v___x_218_, 0);
v_isSharedCheck_233_ = !lean_is_exclusive(v___x_218_);
if (v_isSharedCheck_233_ == 0)
{
lean_object* v_unused_234_; 
v_unused_234_ = lean_ctor_get(v___x_218_, 1);
lean_dec(v_unused_234_);
v___x_221_ = v___x_218_;
v_isShared_222_ = v_isSharedCheck_233_;
goto v_resetjp_220_;
}
else
{
lean_inc(v_toFun_219_);
lean_dec(v___x_218_);
v___x_221_ = lean_box(0);
v_isShared_222_ = v_isSharedCheck_233_;
goto v_resetjp_220_;
}
v_resetjp_220_:
{
lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_228_; 
v___x_223_ = lean_nat_add(v_S_198_, v___x_207_);
v___x_224_ = lean_unsigned_to_nat(1u);
v___x_225_ = lean_nat_add(v___x_223_, v___x_224_);
lean_dec(v___x_223_);
v___x_226_ = lean_nat_add(v___x_225_, v___x_207_);
lean_dec(v___x_207_);
lean_dec(v___x_225_);
if (v_isShared_222_ == 0)
{
lean_ctor_set(v___x_221_, 1, v_c_202_);
lean_ctor_set(v___x_221_, 0, v_t_201_);
v___x_228_ = v___x_221_;
goto v_reusejp_227_;
}
else
{
lean_object* v_reuseFailAlloc_232_; 
v_reuseFailAlloc_232_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_232_, 0, v_t_201_);
lean_ctor_set(v_reuseFailAlloc_232_, 1, v_c_202_);
v___x_228_ = v_reuseFailAlloc_232_;
goto v_reusejp_227_;
}
v_reusejp_227_:
{
lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_231_; 
v___x_229_ = lean_apply_1(v_toFun_219_, v___x_228_);
v___x_230_ = lean_nat_add(v___x_226_, v___x_229_);
lean_dec(v___x_229_);
lean_dec(v___x_226_);
v___x_231_ = lean_apply_1(v_v_200_, v___x_230_);
return v___x_231_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ra___boxed(lean_object* v_S_235_, lean_object* v_dh_236_, lean_object* v_v_237_, lean_object* v_t_238_, lean_object* v_c_239_){
_start:
{
lean_object* v_res_240_; 
v_res_240_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_235_, v_dh_236_, v_v_237_, v_t_238_, v_c_239_);
lean_dec(v_S_235_);
return v_res_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___redArg(lean_object* v_S_241_, lean_object* v_v_242_, lean_object* v_i_243_){
_start:
{
lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; uint8_t v___x_249_; 
v___x_244_ = lean_nat_mul(v_S_241_, v_S_241_);
v___x_245_ = lean_nat_add(v_S_241_, v___x_244_);
v___x_246_ = lean_unsigned_to_nat(1u);
v___x_247_ = lean_nat_add(v___x_245_, v___x_246_);
lean_dec(v___x_245_);
v___x_248_ = lean_nat_add(v___x_247_, v___x_244_);
lean_dec(v___x_244_);
lean_dec(v___x_247_);
v___x_249_ = lean_nat_dec_lt(v_i_243_, v___x_248_);
lean_dec(v___x_248_);
if (v___x_249_ == 0)
{
lean_object* v___x_250_; 
lean_dec(v_i_243_);
lean_dec(v_v_242_);
v___x_250_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_250_;
}
else
{
lean_object* v___x_251_; 
v___x_251_ = lean_apply_1(v_v_242_, v_i_243_);
return v___x_251_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___redArg___boxed(lean_object* v_S_252_, lean_object* v_v_253_, lean_object* v_i_254_){
_start:
{
lean_object* v_res_255_; 
v_res_255_ = lp_TensorEngine_TensorEngine_Blocks_mr___redArg(v_S_252_, v_v_253_, v_i_254_);
lean_dec(v_S_252_);
return v_res_255_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr(lean_object* v_S_256_, lean_object* v_dh_257_, lean_object* v_v_258_, lean_object* v_i_259_){
_start:
{
lean_object* v___x_260_; 
v___x_260_ = lp_TensorEngine_TensorEngine_Blocks_mr___redArg(v_S_256_, v_v_258_, v_i_259_);
return v___x_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mr___boxed(lean_object* v_S_261_, lean_object* v_dh_262_, lean_object* v_v_263_, lean_object* v_i_264_){
_start:
{
lean_object* v_res_265_; 
v_res_265_ = lp_TensorEngine_TensorEngine_Blocks_mr(v_S_261_, v_dh_262_, v_v_263_, v_i_264_);
lean_dec(v_dh_262_);
lean_dec(v_S_261_);
return v_res_265_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG(lean_object* v_S_266_, lean_object* v_p_267_, lean_object* v_p_x27_268_){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; 
v___x_269_ = lean_nat_mul(v_S_266_, v_p_267_);
v___x_270_ = lean_nat_add(v_S_266_, v___x_269_);
lean_dec(v___x_269_);
v___x_271_ = lean_nat_add(v___x_270_, v_p_x27_268_);
lean_dec(v___x_270_);
return v___x_271_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG___boxed(lean_object* v_S_272_, lean_object* v_p_273_, lean_object* v_p_x27_274_){
_start:
{
lean_object* v_res_275_; 
v_res_275_ = lp_TensorEngine_TensorEngine_Blocks_iG(v_S_272_, v_p_273_, v_p_x27_274_);
lean_dec(v_p_x27_274_);
lean_dec(v_p_273_);
lean_dec(v_S_272_);
return v_res_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iR(lean_object* v_S_276_){
_start:
{
lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_277_ = lean_nat_mul(v_S_276_, v_S_276_);
v___x_278_ = lean_nat_add(v_S_276_, v___x_277_);
lean_dec(v___x_277_);
return v___x_278_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iR___boxed(lean_object* v_S_279_){
_start:
{
lean_object* v_res_280_; 
v_res_280_ = lp_TensorEngine_TensorEngine_Blocks_iR(v_S_279_);
lean_dec(v_S_279_);
return v_res_280_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG1(lean_object* v_S_281_, lean_object* v_p_x27_282_, lean_object* v_p_283_){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_284_ = lean_nat_mul(v_S_281_, v_S_281_);
v___x_285_ = lean_nat_add(v_S_281_, v___x_284_);
lean_dec(v___x_284_);
v___x_286_ = lean_unsigned_to_nat(1u);
v___x_287_ = lean_nat_add(v___x_285_, v___x_286_);
lean_dec(v___x_285_);
v___x_288_ = lean_nat_mul(v_S_281_, v_p_x27_282_);
v___x_289_ = lean_nat_add(v___x_287_, v___x_288_);
lean_dec(v___x_288_);
lean_dec(v___x_287_);
v___x_290_ = lean_nat_add(v___x_289_, v_p_283_);
lean_dec(v___x_289_);
return v___x_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_iG1___boxed(lean_object* v_S_291_, lean_object* v_p_x27_292_, lean_object* v_p_293_){
_start:
{
lean_object* v_res_294_; 
v_res_294_ = lp_TensorEngine_TensorEngine_Blocks_iG1(v_S_291_, v_p_x27_292_, v_p_293_);
lean_dec(v_p_293_);
lean_dec(v_p_x27_292_);
lean_dec(v_S_291_);
return v_res_294_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zB(lean_object* v_S_295_, lean_object* v_p_x27_x27_296_, lean_object* v_p_297_){
_start:
{
lean_object* v___x_298_; lean_object* v___x_299_; lean_object* v___x_300_; 
v___x_298_ = lean_nat_mul(v_S_295_, v_p_x27_x27_296_);
v___x_299_ = lean_nat_add(v_S_295_, v___x_298_);
lean_dec(v___x_298_);
v___x_300_ = lean_nat_add(v___x_299_, v_p_297_);
lean_dec(v___x_299_);
return v___x_300_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zB___boxed(lean_object* v_S_301_, lean_object* v_p_x27_x27_302_, lean_object* v_p_303_){
_start:
{
lean_object* v_res_304_; 
v_res_304_ = lp_TensorEngine_TensorEngine_Blocks_zB(v_S_301_, v_p_x27_x27_302_, v_p_303_);
lean_dec(v_p_303_);
lean_dec(v_p_x27_x27_302_);
lean_dec(v_S_301_);
return v_res_304_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zC(lean_object* v_S_305_, lean_object* v_p_x27_x27_306_, lean_object* v_p_307_){
_start:
{
lean_object* v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___x_312_; 
v___x_308_ = lean_nat_mul(v_S_305_, v_S_305_);
v___x_309_ = lean_nat_add(v_S_305_, v___x_308_);
lean_dec(v___x_308_);
v___x_310_ = lean_nat_mul(v_S_305_, v_p_x27_x27_306_);
v___x_311_ = lean_nat_add(v___x_309_, v___x_310_);
lean_dec(v___x_310_);
lean_dec(v___x_309_);
v___x_312_ = lean_nat_add(v___x_311_, v_p_307_);
lean_dec(v___x_311_);
return v___x_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zC___boxed(lean_object* v_S_313_, lean_object* v_p_x27_x27_314_, lean_object* v_p_315_){
_start:
{
lean_object* v_res_316_; 
v_res_316_ = lp_TensorEngine_TensorEngine_Blocks_zC(v_S_313_, v_p_x27_x27_314_, v_p_315_);
lean_dec(v_p_315_);
lean_dec(v_p_x27_x27_314_);
lean_dec(v_S_313_);
return v_res_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__0(lean_object* v_S_317_, lean_object* v_dh_318_, lean_object* v_v_319_, lean_object* v_p_320_, lean_object* v_c_321_){
_start:
{
lean_object* v___x_322_; 
v___x_322_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_317_, v_dh_318_, v_v_319_, v_p_320_, v_c_321_);
return v___x_322_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__0___boxed(lean_object* v_S_323_, lean_object* v_dh_324_, lean_object* v_v_325_, lean_object* v_p_326_, lean_object* v_c_327_){
_start:
{
lean_object* v_res_328_; 
v_res_328_ = lp_TensorEngine_TensorEngine_Blocks_a0___lam__0(v_S_323_, v_dh_324_, v_v_325_, v_p_326_, v_c_327_);
lean_dec(v_S_323_);
return v_res_328_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__1(lean_object* v_S_329_, lean_object* v_dh_330_, lean_object* v_v_331_, lean_object* v_p_332_, lean_object* v_c_333_){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; 
v___x_334_ = lean_unsigned_to_nat(1u);
v___x_335_ = lean_nat_add(v_S_329_, v___x_334_);
v___x_336_ = lean_nat_add(v___x_335_, v_p_332_);
lean_dec(v___x_335_);
v___x_337_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_329_, v_dh_330_, v_v_331_, v___x_336_, v_c_333_);
return v___x_337_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__1___boxed(lean_object* v_S_338_, lean_object* v_dh_339_, lean_object* v_v_340_, lean_object* v_p_341_, lean_object* v_c_342_){
_start:
{
lean_object* v_res_343_; 
v_res_343_ = lp_TensorEngine_TensorEngine_Blocks_a0___lam__1(v_S_338_, v_dh_339_, v_v_340_, v_p_341_, v_c_342_);
lean_dec(v_p_341_);
lean_dec(v_S_338_);
return v_res_343_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__2(lean_object* v_S_344_, lean_object* v_dh_345_, lean_object* v_v_346_, lean_object* v_p_347_, lean_object* v_c_348_){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; 
v___x_349_ = lean_unsigned_to_nat(2u);
v___x_350_ = lean_nat_mul(v___x_349_, v_S_344_);
v___x_351_ = lean_unsigned_to_nat(1u);
v___x_352_ = lean_nat_add(v___x_350_, v___x_351_);
lean_dec(v___x_350_);
v___x_353_ = lean_nat_add(v___x_352_, v_p_347_);
lean_dec(v___x_352_);
v___x_354_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_344_, v_dh_345_, v_v_346_, v___x_353_, v_c_348_);
return v___x_354_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__2___boxed(lean_object* v_S_355_, lean_object* v_dh_356_, lean_object* v_v_357_, lean_object* v_p_358_, lean_object* v_c_359_){
_start:
{
lean_object* v_res_360_; 
v_res_360_ = lp_TensorEngine_TensorEngine_Blocks_a0___lam__2(v_S_355_, v_dh_356_, v_v_357_, v_p_358_, v_c_359_);
lean_dec(v_p_358_);
lean_dec(v_S_355_);
return v_res_360_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__3(lean_object* v_S_361_, lean_object* v_dh_362_, lean_object* v_v_363_, lean_object* v_p_364_, lean_object* v_c_365_){
_start:
{
lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; 
v___x_366_ = lean_unsigned_to_nat(3u);
v___x_367_ = lean_nat_mul(v___x_366_, v_S_361_);
v___x_368_ = lean_unsigned_to_nat(1u);
v___x_369_ = lean_nat_add(v___x_367_, v___x_368_);
lean_dec(v___x_367_);
v___x_370_ = lean_nat_add(v___x_369_, v_p_364_);
lean_dec(v___x_369_);
v___x_371_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_361_, v_dh_362_, v_v_363_, v___x_370_, v_c_365_);
return v___x_371_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__3___boxed(lean_object* v_S_372_, lean_object* v_dh_373_, lean_object* v_v_374_, lean_object* v_p_375_, lean_object* v_c_376_){
_start:
{
lean_object* v_res_377_; 
v_res_377_ = lp_TensorEngine_TensorEngine_Blocks_a0___lam__3(v_S_372_, v_dh_373_, v_v_374_, v_p_375_, v_c_376_);
lean_dec(v_p_375_);
lean_dec(v_S_372_);
return v_res_377_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__4(lean_object* v_S_378_, lean_object* v_dh_379_, lean_object* v_v_380_, lean_object* v_c_381_){
_start:
{
lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; 
v___x_382_ = lean_unsigned_to_nat(4u);
v___x_383_ = lean_nat_mul(v___x_382_, v_S_378_);
v___x_384_ = lean_unsigned_to_nat(1u);
v___x_385_ = lean_nat_add(v___x_383_, v___x_384_);
lean_dec(v___x_383_);
v___x_386_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_378_, v_dh_379_, v_v_380_, v___x_385_, v_c_381_);
return v___x_386_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0___lam__4___boxed(lean_object* v_S_387_, lean_object* v_dh_388_, lean_object* v_v_389_, lean_object* v_c_390_){
_start:
{
lean_object* v_res_391_; 
v_res_391_ = lp_TensorEngine_TensorEngine_Blocks_a0___lam__4(v_S_387_, v_dh_388_, v_v_389_, v_c_390_);
lean_dec(v_S_387_);
return v_res_391_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_a0(lean_object* v_S_392_, lean_object* v_dh_393_, lean_object* v_v_394_){
_start:
{
lean_object* v___f_395_; lean_object* v___f_396_; lean_object* v___f_397_; lean_object* v___f_398_; lean_object* v___f_399_; lean_object* v___x_400_; 
lean_inc_n(v_v_394_, 4);
lean_inc_n(v_dh_393_, 4);
lean_inc_n(v_S_392_, 4);
v___f_395_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_a0___lam__0___boxed), 5, 3);
lean_closure_set(v___f_395_, 0, v_S_392_);
lean_closure_set(v___f_395_, 1, v_dh_393_);
lean_closure_set(v___f_395_, 2, v_v_394_);
v___f_396_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_a0___lam__1___boxed), 5, 3);
lean_closure_set(v___f_396_, 0, v_S_392_);
lean_closure_set(v___f_396_, 1, v_dh_393_);
lean_closure_set(v___f_396_, 2, v_v_394_);
v___f_397_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_a0___lam__2___boxed), 5, 3);
lean_closure_set(v___f_397_, 0, v_S_392_);
lean_closure_set(v___f_397_, 1, v_dh_393_);
lean_closure_set(v___f_397_, 2, v_v_394_);
v___f_398_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_a0___lam__3___boxed), 5, 3);
lean_closure_set(v___f_398_, 0, v_S_392_);
lean_closure_set(v___f_398_, 1, v_dh_393_);
lean_closure_set(v___f_398_, 2, v_v_394_);
v___f_399_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_a0___lam__4___boxed), 4, 3);
lean_closure_set(v___f_399_, 0, v_S_392_);
lean_closure_set(v___f_399_, 1, v_dh_393_);
lean_closure_set(v___f_399_, 2, v_v_394_);
v___x_400_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_400_, 0, v___f_395_);
lean_ctor_set(v___x_400_, 1, v___f_396_);
lean_ctor_set(v___x_400_, 2, v___f_397_);
lean_ctor_set(v___x_400_, 3, v___f_398_);
lean_ctor_set(v___x_400_, 4, v___f_399_);
return v___x_400_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(lean_object* v_S_401_, lean_object* v_ys_402_, lean_object* v_v_403_, lean_object* v_p_404_){
_start:
{
lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___f_407_; lean_object* v___f_408_; 
lean_inc(v_p_404_);
v___x_405_ = lp_TensorEngine_TensorEngine_Blocks_mr___redArg(v_S_401_, v_v_403_, v_p_404_);
v___x_406_ = lean_apply_1(v_ys_402_, v_p_404_);
v___f_407_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_407_, 0, v___x_406_);
v___f_408_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_408_, 0, v___x_405_);
lean_closure_set(v___f_408_, 1, v___f_407_);
return v___f_408_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___redArg___boxed(lean_object* v_S_409_, lean_object* v_ys_410_, lean_object* v_v_411_, lean_object* v_p_412_){
_start:
{
lean_object* v_res_413_; 
v_res_413_ = lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(v_S_409_, v_ys_410_, v_v_411_, v_p_412_);
lean_dec(v_S_409_);
return v_res_413_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam(lean_object* v_S_414_, lean_object* v_dh_415_, lean_object* v_ys_416_, lean_object* v_v_417_, lean_object* v_p_418_){
_start:
{
lean_object* v___x_419_; 
v___x_419_ = lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(v_S_414_, v_ys_416_, v_v_417_, v_p_418_);
return v___x_419_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aLam___boxed(lean_object* v_S_420_, lean_object* v_dh_421_, lean_object* v_ys_422_, lean_object* v_v_423_, lean_object* v_p_424_){
_start:
{
lean_object* v_res_425_; 
v_res_425_ = lp_TensorEngine_TensorEngine_Blocks_aLam(v_S_420_, v_dh_421_, v_ys_422_, v_v_423_, v_p_424_);
lean_dec(v_dh_421_);
lean_dec(v_S_420_);
return v_res_425_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0(lean_object* v_S_426_, lean_object* v_ys_427_, lean_object* v_v_428_, lean_object* v_p_429_, lean_object* v_o_430_, lean_object* v_dh_431_, lean_object* v_c_432_, lean_object* v_p_x27_x27_433_){
_start:
{
lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___f_446_; lean_object* v___f_447_; 
lean_inc(v_p_x27_x27_433_);
lean_inc_n(v_v_428_, 2);
v___x_434_ = lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(v_S_426_, v_ys_427_, v_v_428_, v_p_x27_x27_433_);
v___x_435_ = lean_nat_mul(v_S_426_, v_p_x27_x27_433_);
lean_dec(v_p_x27_x27_433_);
v___x_436_ = lean_nat_add(v_S_426_, v___x_435_);
v___x_437_ = lean_nat_add(v___x_436_, v_p_429_);
lean_dec(v___x_436_);
v___x_438_ = lean_nat_add(v_o_430_, v___x_437_);
lean_dec(v___x_437_);
lean_inc(v_c_432_);
lean_inc(v_dh_431_);
v___x_439_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_426_, v_dh_431_, v_v_428_, v___x_438_, v_c_432_);
v___x_440_ = lean_nat_mul(v_S_426_, v_S_426_);
v___x_441_ = lean_nat_add(v_S_426_, v___x_440_);
lean_dec(v___x_440_);
v___x_442_ = lean_nat_add(v___x_441_, v___x_435_);
lean_dec(v___x_435_);
lean_dec(v___x_441_);
v___x_443_ = lean_nat_add(v___x_442_, v_p_429_);
lean_dec(v___x_442_);
v___x_444_ = lean_nat_add(v_o_430_, v___x_443_);
lean_dec(v___x_443_);
v___x_445_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_426_, v_dh_431_, v_v_428_, v___x_444_, v_c_432_);
v___f_446_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_446_, 0, v___x_439_);
lean_closure_set(v___f_446_, 1, v___x_445_);
v___f_447_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_447_, 0, v___x_434_);
lean_closure_set(v___f_447_, 1, v___f_446_);
return v___f_447_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0___boxed(lean_object* v_S_448_, lean_object* v_ys_449_, lean_object* v_v_450_, lean_object* v_p_451_, lean_object* v_o_452_, lean_object* v_dh_453_, lean_object* v_c_454_, lean_object* v_p_x27_x27_455_){
_start:
{
lean_object* v_res_456_; 
v_res_456_ = lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0(v_S_448_, v_ys_449_, v_v_450_, v_p_451_, v_o_452_, v_dh_453_, v_c_454_, v_p_x27_x27_455_);
lean_dec(v_o_452_);
lean_dec(v_p_451_);
lean_dec(v_S_448_);
return v_res_456_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aComb(lean_object* v_S_457_, lean_object* v_dh_458_, lean_object* v_ys_459_, lean_object* v_v_460_, lean_object* v_o_461_, lean_object* v_p_462_, lean_object* v_c_463_){
_start:
{
lean_object* v___f_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___f_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___f_471_; 
lean_inc(v_c_463_);
lean_inc(v_dh_458_);
lean_inc(v_o_461_);
lean_inc_n(v_p_462_, 2);
lean_inc_n(v_v_460_, 2);
lean_inc(v_ys_459_);
lean_inc(v_S_457_);
v___f_464_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_aComb___lam__0___boxed), 8, 7);
lean_closure_set(v___f_464_, 0, v_S_457_);
lean_closure_set(v___f_464_, 1, v_ys_459_);
lean_closure_set(v___f_464_, 2, v_v_460_);
lean_closure_set(v___f_464_, 3, v_p_462_);
lean_closure_set(v___f_464_, 4, v_o_461_);
lean_closure_set(v___f_464_, 5, v_dh_458_);
lean_closure_set(v___f_464_, 6, v_c_463_);
v___x_465_ = lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(v_S_457_, v_ys_459_, v_v_460_, v_p_462_);
v___x_466_ = lean_nat_add(v_o_461_, v_p_462_);
lean_dec(v_p_462_);
lean_dec(v_o_461_);
v___x_467_ = lp_TensorEngine_TensorEngine_Blocks_ra(v_S_457_, v_dh_458_, v_v_460_, v___x_466_, v_c_463_);
v___f_468_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_468_, 0, v___x_465_);
lean_closure_set(v___f_468_, 1, v___x_467_);
v___x_469_ = l_List_finRange(v_S_457_);
v___x_470_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_469_, v___f_464_);
v___f_471_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_471_, 0, v___f_468_);
lean_closure_set(v___f_471_, 1, v___x_470_);
return v___f_471_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0(lean_object* v_S_472_, lean_object* v_ys_473_, lean_object* v_v_474_, lean_object* v_p_475_){
_start:
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___f_478_; 
lean_inc(v_p_475_);
lean_inc(v_v_474_);
v___x_476_ = lp_TensorEngine_TensorEngine_Blocks_aLam___redArg(v_S_472_, v_ys_473_, v_v_474_, v_p_475_);
v___x_477_ = lp_TensorEngine_TensorEngine_Blocks_mr___redArg(v_S_472_, v_v_474_, v_p_475_);
v___f_478_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_478_, 0, v___x_476_);
lean_closure_set(v___f_478_, 1, v___x_477_);
return v___f_478_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0___boxed(lean_object* v_S_479_, lean_object* v_ys_480_, lean_object* v_v_481_, lean_object* v_p_482_){
_start:
{
lean_object* v_res_483_; 
v_res_483_ = lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0(v_S_479_, v_ys_480_, v_v_481_, v_p_482_);
lean_dec(v_S_479_);
return v_res_483_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg(lean_object* v_S_484_, lean_object* v_00_u03b7_485_, lean_object* v_ys_486_, lean_object* v_v_487_){
_start:
{
lean_object* v___f_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___f_494_; lean_object* v___f_495_; lean_object* v___f_496_; 
lean_inc(v_v_487_);
lean_inc(v_S_484_);
v___f_488_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg___lam__0___boxed), 4, 3);
lean_closure_set(v___f_488_, 0, v_S_484_);
lean_closure_set(v___f_488_, 1, v_ys_486_);
lean_closure_set(v___f_488_, 2, v_v_487_);
v___x_489_ = lean_nat_mul(v_S_484_, v_S_484_);
v___x_490_ = lean_nat_add(v_S_484_, v___x_489_);
lean_dec(v___x_489_);
v___x_491_ = lp_TensorEngine_TensorEngine_Blocks_mr___redArg(v_S_484_, v_v_487_, v___x_490_);
v___x_492_ = l_List_finRange(v_S_484_);
v___x_493_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_492_, v___f_488_);
v___f_494_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_494_, 0, v_00_u03b7_485_);
lean_closure_set(v___f_494_, 1, v___x_493_);
v___f_495_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_495_, 0, v___f_494_);
v___f_496_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_496_, 0, v___x_491_);
lean_closure_set(v___f_496_, 1, v___f_495_);
return v___f_496_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1(lean_object* v_S_497_, lean_object* v_dh_498_, lean_object* v_00_u03b7_499_, lean_object* v_ys_500_, lean_object* v_v_501_){
_start:
{
lean_object* v___x_502_; 
v___x_502_ = lp_TensorEngine_TensorEngine_Blocks_aRR1___redArg(v_S_497_, v_00_u03b7_499_, v_ys_500_, v_v_501_);
return v___x_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aRR1___boxed(lean_object* v_S_503_, lean_object* v_dh_504_, lean_object* v_00_u03b7_505_, lean_object* v_ys_506_, lean_object* v_v_507_){
_start:
{
lean_object* v_res_508_; 
v_res_508_ = lp_TensorEngine_TensorEngine_Blocks_aRR1(v_S_503_, v_dh_504_, v_00_u03b7_505_, v_ys_506_, v_v_507_);
lean_dec(v_dh_504_);
return v_res_508_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0(lean_object* v___x_509_, lean_object* v___x_510_, lean_object* v___x_511_, lean_object* v___y_512_){
_start:
{
lean_object* v___x_513_; 
v___x_513_ = l_Fin_addCases___redArg(v___x_509_, v___x_510_, v___x_511_, v___y_512_);
return v___x_513_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0___boxed(lean_object* v___x_514_, lean_object* v___x_515_, lean_object* v___x_516_, lean_object* v___y_517_){
_start:
{
lean_object* v_res_518_; 
v_res_518_ = lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0(v___x_514_, v___x_515_, v___x_516_, v___y_517_);
lean_dec(v___x_514_);
return v_res_518_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1(lean_object* v___x_519_, lean_object* v___f_520_, lean_object* v___x_521_, lean_object* v___y_522_){
_start:
{
lean_object* v___x_523_; 
v___x_523_ = l_Fin_addCases___redArg(v___x_519_, v___f_520_, v___x_521_, v___y_522_);
return v___x_523_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1___boxed(lean_object* v___x_524_, lean_object* v___f_525_, lean_object* v___x_526_, lean_object* v___y_527_){
_start:
{
lean_object* v_res_528_; 
v_res_528_ = lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1(v___x_524_, v___f_525_, v___x_526_, v___y_527_);
lean_dec(v___x_524_);
return v_res_528_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_aVec(lean_object* v_S_529_, lean_object* v_dh_530_, lean_object* v_st_531_, lean_object* v_a_532_){
_start:
{
lean_object* v_x_533_; lean_object* v_q_534_; lean_object* v_k_535_; lean_object* v_vv_536_; lean_object* v_u_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___f_544_; lean_object* v___x_545_; lean_object* v___f_546_; lean_object* v___x_547_; lean_object* v___f_548_; lean_object* v___x_549_; 
v_x_533_ = lean_ctor_get(v_st_531_, 0);
lean_inc(v_x_533_);
v_q_534_ = lean_ctor_get(v_st_531_, 1);
lean_inc(v_q_534_);
v_k_535_ = lean_ctor_get(v_st_531_, 2);
lean_inc(v_k_535_);
v_vv_536_ = lean_ctor_get(v_st_531_, 3);
lean_inc(v_vv_536_);
v_u_537_ = lean_ctor_get(v_st_531_, 4);
lean_inc(v_u_537_);
lean_dec_ref(v_st_531_);
v___x_538_ = lean_nat_mul(v_S_529_, v_dh_530_);
v___x_539_ = lean_nat_add(v___x_538_, v___x_538_);
v___x_540_ = lean_nat_add(v___x_539_, v___x_538_);
v___x_541_ = lean_nat_add(v___x_540_, v___x_538_);
lean_inc_n(v_S_529_, 3);
lean_inc_n(v_dh_530_, 3);
v___x_542_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_542_, 0, v_dh_530_);
lean_closure_set(v___x_542_, 1, v_S_529_);
lean_closure_set(v___x_542_, 2, v_x_533_);
v___x_543_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_543_, 0, v_dh_530_);
lean_closure_set(v___x_543_, 1, v_S_529_);
lean_closure_set(v___x_543_, 2, v_q_534_);
v___f_544_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_aVec___lam__0___boxed), 4, 3);
lean_closure_set(v___f_544_, 0, v___x_538_);
lean_closure_set(v___f_544_, 1, v___x_542_);
lean_closure_set(v___f_544_, 2, v___x_543_);
v___x_545_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_545_, 0, v_dh_530_);
lean_closure_set(v___x_545_, 1, v_S_529_);
lean_closure_set(v___x_545_, 2, v_k_535_);
v___f_546_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1___boxed), 4, 3);
lean_closure_set(v___f_546_, 0, v___x_539_);
lean_closure_set(v___f_546_, 1, v___f_544_);
lean_closure_set(v___f_546_, 2, v___x_545_);
v___x_547_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_547_, 0, v_dh_530_);
lean_closure_set(v___x_547_, 1, v_S_529_);
lean_closure_set(v___x_547_, 2, v_vv_536_);
v___f_548_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_aVec___lam__1___boxed), 4, 3);
lean_closure_set(v___f_548_, 0, v___x_540_);
lean_closure_set(v___f_548_, 1, v___f_546_);
lean_closure_set(v___f_548_, 2, v___x_547_);
v___x_549_ = l_Fin_addCases___redArg(v___x_541_, v___f_548_, v_u_537_, v_a_532_);
lean_dec(v___x_541_);
return v___x_549_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainAll(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
