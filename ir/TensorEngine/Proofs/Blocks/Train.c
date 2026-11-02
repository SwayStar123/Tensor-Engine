// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Train
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Backward public import TensorEngine.Proofs.Blocks.Stat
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_hMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trDI(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trDI___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momN(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momN___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rv(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rv___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trDI(lean_object* v_S_1_, lean_object* v_dh_2_, lean_object* v_w_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_w_3_, v_S_1_);
if (v___x_4_ == 0)
{
lean_inc(v_dh_2_);
return v_dh_2_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(1u);
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trDI___boxed(lean_object* v_S_6_, lean_object* v_dh_7_, lean_object* v_w_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Blocks_trDI(v_S_6_, v_dh_7_, v_w_8_);
lean_dec(v_w_8_);
lean_dec(v_dh_7_);
lean_dec(v_S_6_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__0(lean_object* v_dh_10_, lean_object* v_w_11_, lean_object* v_a_12_, lean_object* v_b_13_){
_start:
{
lean_object* v___x_14_; lean_object* v_toFun_15_; lean_object* v_toFun_16_; lean_object* v___x_18_; uint8_t v_isShared_19_; uint8_t v_isSharedCheck_26_; 
v___x_14_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_10_);
v_toFun_15_ = lean_ctor_get(v___x_14_, 0);
lean_inc(v_toFun_15_);
v_toFun_16_ = lean_ctor_get(v___x_14_, 0);
v_isSharedCheck_26_ = !lean_is_exclusive(v___x_14_);
if (v_isSharedCheck_26_ == 0)
{
lean_object* v_unused_27_; 
v_unused_27_ = lean_ctor_get(v___x_14_, 1);
lean_dec(v_unused_27_);
v___x_18_ = v___x_14_;
v_isShared_19_ = v_isSharedCheck_26_;
goto v_resetjp_17_;
}
else
{
lean_inc(v_toFun_16_);
lean_dec(v___x_14_);
v___x_18_ = lean_box(0);
v_isShared_19_ = v_isSharedCheck_26_;
goto v_resetjp_17_;
}
v_resetjp_17_:
{
lean_object* v___x_21_; 
if (v_isShared_19_ == 0)
{
lean_ctor_set(v___x_18_, 1, v_a_12_);
lean_ctor_set(v___x_18_, 0, v_w_11_);
v___x_21_ = v___x_18_;
goto v_reusejp_20_;
}
else
{
lean_object* v_reuseFailAlloc_25_; 
v_reuseFailAlloc_25_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_25_, 0, v_w_11_);
lean_ctor_set(v_reuseFailAlloc_25_, 1, v_a_12_);
v___x_21_ = v_reuseFailAlloc_25_;
goto v_reusejp_20_;
}
v_reusejp_20_:
{
lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_22_ = lean_apply_1(v_toFun_15_, v___x_21_);
v___x_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_23_, 0, v___x_22_);
lean_ctor_set(v___x_23_, 1, v_b_13_);
v___x_24_ = lean_apply_1(v_toFun_16_, v___x_23_);
return v___x_24_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1(lean_object* v_x_28_, lean_object* v_x_29_, lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1___boxed(lean_object* v_x_32_, lean_object* v_x_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__1(v_x_32_, v_x_33_, v_x_34_);
lean_dec(v_x_34_);
lean_dec(v_x_33_);
lean_dec(v_x_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2(lean_object* v_x_36_){
_start:
{
lean_object* v___x_37_; 
v___x_37_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2___boxed(lean_object* v_x_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__2(v_x_38_);
lean_dec(v_x_38_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3(lean_object* v_dh_40_, lean_object* v_x_41_){
_start:
{
lean_inc(v_dh_40_);
return v_dh_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3___boxed(lean_object* v_dh_42_, lean_object* v_x_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3(v_dh_42_, v_x_43_);
lean_dec(v_x_43_);
lean_dec(v_dh_42_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4(lean_object* v_S_45_, lean_object* v___x_46_, lean_object* v_dh_47_, lean_object* v_k_48_, lean_object* v_x_49_, lean_object* v_u_50_, lean_object* v_b_51_){
_start:
{
uint8_t v___x_52_; 
v___x_52_ = lean_nat_dec_lt(v_k_48_, v_S_45_);
if (v___x_52_ == 0)
{
lean_object* v___x_53_; uint8_t v___x_54_; 
v___x_53_ = lean_nat_mul(v___x_46_, v_S_45_);
v___x_54_ = lean_nat_dec_lt(v_k_48_, v___x_53_);
if (v___x_54_ == 0)
{
uint8_t v___x_55_; 
lean_dec(v_b_51_);
lean_dec(v_u_50_);
v___x_55_ = lean_nat_dec_eq(v_k_48_, v___x_53_);
lean_dec(v___x_53_);
if (v___x_55_ == 0)
{
lean_object* v___x_56_; 
v___x_56_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_56_;
}
else
{
lean_object* v___x_57_; 
v___x_57_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_57_;
}
}
else
{
lean_object* v___x_58_; lean_object* v___x_59_; 
lean_dec(v___x_53_);
v___x_58_ = lean_nat_mod(v_k_48_, v_S_45_);
v___x_59_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_47_, v_k_48_, v_u_50_, v___x_58_, v_b_51_);
return v___x_59_;
}
}
else
{
lean_object* v___x_60_; 
lean_dec(v_b_51_);
lean_dec(v_u_50_);
v___x_60_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_60_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4___boxed(lean_object* v_S_61_, lean_object* v___x_62_, lean_object* v_dh_63_, lean_object* v_k_64_, lean_object* v_x_65_, lean_object* v_u_66_, lean_object* v_b_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4(v_S_61_, v___x_62_, v_dh_63_, v_k_64_, v_x_65_, v_u_66_, v_b_67_);
lean_dec(v_x_65_);
lean_dec(v_k_64_);
lean_dec(v_dh_63_);
lean_dec(v___x_62_);
lean_dec(v_S_61_);
return v_res_68_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5(lean_object* v___x_69_, lean_object* v_S_70_, lean_object* v_k_71_){
_start:
{
lean_object* v___x_72_; uint8_t v___x_73_; 
v___x_72_ = lean_nat_mul(v___x_69_, v_S_70_);
v___x_73_ = lean_nat_dec_eq(v_k_71_, v___x_72_);
lean_dec(v___x_72_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5___boxed(lean_object* v___x_74_, lean_object* v_S_75_, lean_object* v_k_76_){
_start:
{
uint8_t v_res_77_; lean_object* v_r_78_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5(v___x_74_, v_S_75_, v_k_76_);
lean_dec(v_k_76_);
lean_dec(v_S_75_);
lean_dec(v___x_74_);
v_r_78_ = lean_box(v_res_77_);
return v_r_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(lean_object* v_S_81_, lean_object* v_dh_82_){
_start:
{
lean_object* v___f_83_; lean_object* v___f_84_; lean_object* v___f_85_; lean_object* v___f_86_; lean_object* v___x_87_; lean_object* v___f_88_; lean_object* v___f_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
lean_inc_n(v_dh_82_, 4);
v___f_83_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__0), 4, 1);
lean_closure_set(v___f_83_, 0, v_dh_82_);
v___f_84_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__0));
v___f_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___closed__1));
v___f_86_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__3___boxed), 2, 1);
lean_closure_set(v___f_86_, 0, v_dh_82_);
v___x_87_ = lean_unsigned_to_nat(4u);
lean_inc_n(v_S_81_, 3);
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__4___boxed), 7, 3);
lean_closure_set(v___f_88_, 0, v_S_81_);
lean_closure_set(v___f_88_, 1, v___x_87_);
lean_closure_set(v___f_88_, 2, v_dh_82_);
v___f_89_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg___lam__5___boxed), 3, 2);
lean_closure_set(v___f_89_, 0, v___x_87_);
lean_closure_set(v___f_89_, 1, v_S_81_);
v___x_90_ = lean_nat_add(v_S_81_, v___x_87_);
v___x_91_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trDI___boxed), 3, 2);
lean_closure_set(v___x_91_, 0, v_S_81_);
lean_closure_set(v___x_91_, 1, v_dh_82_);
v___x_92_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_hMat___boxed), 2, 1);
lean_closure_set(v___x_92_, 0, v_S_81_);
v___x_93_ = lean_nat_mul(v___x_90_, v_dh_82_);
v___x_94_ = lean_nat_mul(v___x_93_, v_dh_82_);
lean_dec(v_dh_82_);
lean_dec(v___x_93_);
v___x_95_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_95_, 0, v___x_90_);
lean_ctor_set(v___x_95_, 1, v___f_86_);
lean_ctor_set(v___x_95_, 2, v___x_91_);
lean_ctor_set(v___x_95_, 3, v___x_92_);
lean_ctor_set(v___x_95_, 4, v___f_89_);
lean_ctor_set(v___x_95_, 5, v___f_85_);
lean_ctor_set(v___x_95_, 6, v___f_88_);
lean_ctor_set(v___x_95_, 7, v___f_84_);
lean_ctor_set(v___x_95_, 8, v___x_94_);
lean_ctor_set(v___x_95_, 9, v___f_83_);
return v___x_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec(lean_object* v_S_96_, lean_object* v_dh_97_, lean_object* v_hdh_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v_S_96_, v_dh_97_);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momN(lean_object* v_S_100_, lean_object* v_T_101_){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_102_ = lean_nat_mul(v_S_100_, v_S_100_);
v___x_103_ = lean_unsigned_to_nat(1u);
v___x_104_ = lean_nat_add(v_T_101_, v___x_103_);
v___x_105_ = lean_nat_mul(v___x_104_, v_S_100_);
lean_dec(v___x_104_);
v___x_106_ = lean_nat_add(v___x_102_, v___x_105_);
lean_dec(v___x_105_);
lean_dec(v___x_102_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momN___boxed(lean_object* v_S_107_, lean_object* v_T_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine_TensorEngine_Blocks_momN(v_S_107_, v_T_108_);
lean_dec(v_T_108_);
lean_dec(v_S_107_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG___redArg(lean_object* v_S_110_, lean_object* v_p_111_, lean_object* v_p_x27_112_){
_start:
{
lean_object* v___x_113_; lean_object* v_toFun_114_; lean_object* v___x_116_; uint8_t v_isShared_117_; uint8_t v_isSharedCheck_122_; 
v___x_113_ = lp_mathlib_finProdFinEquiv___redArg(v_S_110_);
v_toFun_114_ = lean_ctor_get(v___x_113_, 0);
v_isSharedCheck_122_ = !lean_is_exclusive(v___x_113_);
if (v_isSharedCheck_122_ == 0)
{
lean_object* v_unused_123_; 
v_unused_123_ = lean_ctor_get(v___x_113_, 1);
lean_dec(v_unused_123_);
v___x_116_ = v___x_113_;
v_isShared_117_ = v_isSharedCheck_122_;
goto v_resetjp_115_;
}
else
{
lean_inc(v_toFun_114_);
lean_dec(v___x_113_);
v___x_116_ = lean_box(0);
v_isShared_117_ = v_isSharedCheck_122_;
goto v_resetjp_115_;
}
v_resetjp_115_:
{
lean_object* v___x_119_; 
if (v_isShared_117_ == 0)
{
lean_ctor_set(v___x_116_, 1, v_p_x27_112_);
lean_ctor_set(v___x_116_, 0, v_p_111_);
v___x_119_ = v___x_116_;
goto v_reusejp_118_;
}
else
{
lean_object* v_reuseFailAlloc_121_; 
v_reuseFailAlloc_121_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_121_, 0, v_p_111_);
lean_ctor_set(v_reuseFailAlloc_121_, 1, v_p_x27_112_);
v___x_119_ = v_reuseFailAlloc_121_;
goto v_reusejp_118_;
}
v_reusejp_118_:
{
lean_object* v___x_120_; 
v___x_120_ = lean_apply_1(v_toFun_114_, v___x_119_);
return v___x_120_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG(lean_object* v_S_124_, lean_object* v_T_125_, lean_object* v_p_126_, lean_object* v_p_x27_127_){
_start:
{
lean_object* v___x_128_; 
v___x_128_ = lp_TensorEngine_TensorEngine_Blocks_idxG___redArg(v_S_124_, v_p_126_, v_p_x27_127_);
return v___x_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxG___boxed(lean_object* v_S_129_, lean_object* v_T_130_, lean_object* v_p_131_, lean_object* v_p_x27_132_){
_start:
{
lean_object* v_res_133_; 
v_res_133_ = lp_TensorEngine_TensorEngine_Blocks_idxG(v_S_129_, v_T_130_, v_p_131_, v_p_x27_132_);
lean_dec(v_T_130_);
return v_res_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF___redArg(lean_object* v_S_134_, lean_object* v_t_135_, lean_object* v_p_136_){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v_toFun_139_; lean_object* v___x_141_; uint8_t v_isShared_142_; uint8_t v_isSharedCheck_148_; 
v___x_137_ = lean_nat_mul(v_S_134_, v_S_134_);
v___x_138_ = lp_mathlib_finProdFinEquiv___redArg(v_S_134_);
v_toFun_139_ = lean_ctor_get(v___x_138_, 0);
v_isSharedCheck_148_ = !lean_is_exclusive(v___x_138_);
if (v_isSharedCheck_148_ == 0)
{
lean_object* v_unused_149_; 
v_unused_149_ = lean_ctor_get(v___x_138_, 1);
lean_dec(v_unused_149_);
v___x_141_ = v___x_138_;
v_isShared_142_ = v_isSharedCheck_148_;
goto v_resetjp_140_;
}
else
{
lean_inc(v_toFun_139_);
lean_dec(v___x_138_);
v___x_141_ = lean_box(0);
v_isShared_142_ = v_isSharedCheck_148_;
goto v_resetjp_140_;
}
v_resetjp_140_:
{
lean_object* v___x_144_; 
if (v_isShared_142_ == 0)
{
lean_ctor_set(v___x_141_, 1, v_p_136_);
lean_ctor_set(v___x_141_, 0, v_t_135_);
v___x_144_ = v___x_141_;
goto v_reusejp_143_;
}
else
{
lean_object* v_reuseFailAlloc_147_; 
v_reuseFailAlloc_147_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_147_, 0, v_t_135_);
lean_ctor_set(v_reuseFailAlloc_147_, 1, v_p_136_);
v___x_144_ = v_reuseFailAlloc_147_;
goto v_reusejp_143_;
}
v_reusejp_143_:
{
lean_object* v___x_145_; lean_object* v___x_146_; 
v___x_145_ = lean_apply_1(v_toFun_139_, v___x_144_);
v___x_146_ = lean_nat_add(v___x_137_, v___x_145_);
lean_dec(v___x_145_);
lean_dec(v___x_137_);
return v___x_146_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF(lean_object* v_S_150_, lean_object* v_T_151_, lean_object* v_t_152_, lean_object* v_p_153_){
_start:
{
lean_object* v___x_154_; 
v___x_154_ = lp_TensorEngine_TensorEngine_Blocks_idxF___redArg(v_S_150_, v_t_152_, v_p_153_);
return v___x_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxF___boxed(lean_object* v_S_155_, lean_object* v_T_156_, lean_object* v_t_157_, lean_object* v_p_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine_TensorEngine_Blocks_idxF(v_S_155_, v_T_156_, v_t_157_, v_p_158_);
lean_dec(v_T_156_);
return v_res_159_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rv(lean_object* v_S_160_, lean_object* v_dh_161_, lean_object* v_T_162_, lean_object* v_v_163_, lean_object* v_t_164_, lean_object* v_c_165_){
_start:
{
lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; uint8_t v___x_170_; 
v___x_166_ = lean_unsigned_to_nat(4u);
v___x_167_ = lean_nat_mul(v___x_166_, v_S_160_);
v___x_168_ = lean_unsigned_to_nat(1u);
v___x_169_ = lean_nat_add(v___x_167_, v___x_168_);
lean_dec(v___x_167_);
v___x_170_ = lean_nat_dec_lt(v_t_164_, v___x_169_);
lean_dec(v___x_169_);
if (v___x_170_ == 0)
{
lean_object* v___x_171_; 
lean_dec(v_c_165_);
lean_dec(v_t_164_);
lean_dec(v_v_163_);
lean_dec(v_dh_161_);
v___x_171_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_171_;
}
else
{
uint8_t v___x_172_; 
v___x_172_ = lean_nat_dec_lt(v_c_165_, v_dh_161_);
if (v___x_172_ == 0)
{
lean_object* v___x_173_; 
lean_dec(v_c_165_);
lean_dec(v_t_164_);
lean_dec(v_v_163_);
lean_dec(v_dh_161_);
v___x_173_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_173_;
}
else
{
lean_object* v___x_174_; lean_object* v_toFun_175_; lean_object* v___x_177_; uint8_t v_isShared_178_; uint8_t v_isSharedCheck_189_; 
v___x_174_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_161_);
v_toFun_175_ = lean_ctor_get(v___x_174_, 0);
v_isSharedCheck_189_ = !lean_is_exclusive(v___x_174_);
if (v_isSharedCheck_189_ == 0)
{
lean_object* v_unused_190_; 
v_unused_190_ = lean_ctor_get(v___x_174_, 1);
lean_dec(v_unused_190_);
v___x_177_ = v___x_174_;
v_isShared_178_ = v_isSharedCheck_189_;
goto v_resetjp_176_;
}
else
{
lean_inc(v_toFun_175_);
lean_dec(v___x_174_);
v___x_177_ = lean_box(0);
v_isShared_178_ = v_isSharedCheck_189_;
goto v_resetjp_176_;
}
v_resetjp_176_:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_184_; 
v___x_179_ = lean_nat_mul(v_S_160_, v_S_160_);
v___x_180_ = lean_nat_add(v_T_162_, v___x_168_);
v___x_181_ = lean_nat_mul(v___x_180_, v_S_160_);
lean_dec(v___x_180_);
v___x_182_ = lean_nat_add(v___x_179_, v___x_181_);
lean_dec(v___x_181_);
lean_dec(v___x_179_);
if (v_isShared_178_ == 0)
{
lean_ctor_set(v___x_177_, 1, v_c_165_);
lean_ctor_set(v___x_177_, 0, v_t_164_);
v___x_184_ = v___x_177_;
goto v_reusejp_183_;
}
else
{
lean_object* v_reuseFailAlloc_188_; 
v_reuseFailAlloc_188_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_188_, 0, v_t_164_);
lean_ctor_set(v_reuseFailAlloc_188_, 1, v_c_165_);
v___x_184_ = v_reuseFailAlloc_188_;
goto v_reusejp_183_;
}
v_reusejp_183_:
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_185_ = lean_apply_1(v_toFun_175_, v___x_184_);
v___x_186_ = lean_nat_add(v___x_182_, v___x_185_);
lean_dec(v___x_185_);
lean_dec(v___x_182_);
v___x_187_ = lean_apply_1(v_v_163_, v___x_186_);
return v___x_187_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rv___boxed(lean_object* v_S_191_, lean_object* v_dh_192_, lean_object* v_T_193_, lean_object* v_v_194_, lean_object* v_t_195_, lean_object* v_c_196_){
_start:
{
lean_object* v_res_197_; 
v_res_197_ = lp_TensorEngine_TensorEngine_Blocks_rv(v_S_191_, v_dh_192_, v_T_193_, v_v_194_, v_t_195_, v_c_196_);
lean_dec(v_T_193_);
lean_dec(v_S_191_);
return v_res_197_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm___redArg(lean_object* v_S_198_, lean_object* v_v_199_, lean_object* v_p_200_, lean_object* v_p_x27_201_){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_202_ = lp_TensorEngine_TensorEngine_Blocks_idxG___redArg(v_S_198_, v_p_200_, v_p_x27_201_);
v___x_203_ = lean_apply_1(v_v_199_, v___x_202_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm(lean_object* v_S_204_, lean_object* v_dh_205_, lean_object* v_T_206_, lean_object* v_v_207_, lean_object* v_p_208_, lean_object* v_p_x27_209_){
_start:
{
lean_object* v___x_210_; 
v___x_210_ = lp_TensorEngine_TensorEngine_Blocks_gm___redArg(v_S_204_, v_v_207_, v_p_208_, v_p_x27_209_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gm___boxed(lean_object* v_S_211_, lean_object* v_dh_212_, lean_object* v_T_213_, lean_object* v_v_214_, lean_object* v_p_215_, lean_object* v_p_x27_216_){
_start:
{
lean_object* v_res_217_; 
v_res_217_ = lp_TensorEngine_TensorEngine_Blocks_gm(v_S_211_, v_dh_212_, v_T_213_, v_v_214_, v_p_215_, v_p_x27_216_);
lean_dec(v_T_213_);
lean_dec(v_dh_212_);
return v_res_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___redArg(lean_object* v_S_218_, lean_object* v_T_219_, lean_object* v_v_220_, lean_object* v_t_221_, lean_object* v_p_222_){
_start:
{
lean_object* v___x_223_; lean_object* v___x_224_; uint8_t v___x_225_; 
v___x_223_ = lean_unsigned_to_nat(1u);
v___x_224_ = lean_nat_add(v_T_219_, v___x_223_);
v___x_225_ = lean_nat_dec_lt(v_t_221_, v___x_224_);
lean_dec(v___x_224_);
if (v___x_225_ == 0)
{
lean_object* v___x_226_; 
lean_dec(v_p_222_);
lean_dec(v_t_221_);
lean_dec(v_v_220_);
lean_dec(v_S_218_);
v___x_226_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_226_;
}
else
{
lean_object* v___x_227_; lean_object* v___x_228_; 
v___x_227_ = lp_TensorEngine_TensorEngine_Blocks_idxF___redArg(v_S_218_, v_t_221_, v_p_222_);
v___x_228_ = lean_apply_1(v_v_220_, v___x_227_);
return v___x_228_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___redArg___boxed(lean_object* v_S_229_, lean_object* v_T_230_, lean_object* v_v_231_, lean_object* v_t_232_, lean_object* v_p_233_){
_start:
{
lean_object* v_res_234_; 
v_res_234_ = lp_TensorEngine_TensorEngine_Blocks_fm___redArg(v_S_229_, v_T_230_, v_v_231_, v_t_232_, v_p_233_);
lean_dec(v_T_230_);
return v_res_234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm(lean_object* v_S_235_, lean_object* v_dh_236_, lean_object* v_T_237_, lean_object* v_v_238_, lean_object* v_t_239_, lean_object* v_p_240_){
_start:
{
lean_object* v___x_241_; 
v___x_241_ = lp_TensorEngine_TensorEngine_Blocks_fm___redArg(v_S_235_, v_T_237_, v_v_238_, v_t_239_, v_p_240_);
return v___x_241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fm___boxed(lean_object* v_S_242_, lean_object* v_dh_243_, lean_object* v_T_244_, lean_object* v_v_245_, lean_object* v_t_246_, lean_object* v_p_247_){
_start:
{
lean_object* v_res_248_; 
v_res_248_ = lp_TensorEngine_TensorEngine_Blocks_fm(v_S_242_, v_dh_243_, v_T_244_, v_v_245_, v_t_246_, v_p_247_);
lean_dec(v_T_244_);
lean_dec(v_dh_243_);
return v_res_248_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__0(lean_object* v_S_249_, lean_object* v_G_250_, lean_object* v_j_251_){
_start:
{
lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v_toFun_254_; lean_object* v___x_255_; lean_object* v_fst_256_; lean_object* v_snd_257_; lean_object* v___x_258_; 
v___x_252_ = lp_mathlib_finProdFinEquiv___redArg(v_S_249_);
v___x_253_ = lp_mathlib_Equiv_symm___redArg(v___x_252_);
v_toFun_254_ = lean_ctor_get(v___x_253_, 0);
lean_inc(v_toFun_254_);
lean_dec_ref(v___x_253_);
v___x_255_ = lean_apply_1(v_toFun_254_, v_j_251_);
v_fst_256_ = lean_ctor_get(v___x_255_, 0);
lean_inc(v_fst_256_);
v_snd_257_ = lean_ctor_get(v___x_255_, 1);
lean_inc(v_snd_257_);
lean_dec_ref(v___x_255_);
v___x_258_ = lean_apply_2(v_G_250_, v_fst_256_, v_snd_257_);
return v___x_258_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1(lean_object* v_x_259_){
_start:
{
lean_object* v___x_260_; 
v___x_260_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1___boxed(lean_object* v_x_261_){
_start:
{
lean_object* v_res_262_; 
v_res_262_ = lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__1(v_x_261_);
lean_dec(v_x_261_);
return v_res_262_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg(lean_object* v_S_264_, lean_object* v_G_265_, lean_object* v_i_266_){
_start:
{
lean_object* v___f_267_; lean_object* v___f_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
lean_inc(v_S_264_);
v___f_267_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___lam__0), 3, 2);
lean_closure_set(v___f_267_, 0, v_S_264_);
lean_closure_set(v___f_267_, 1, v_G_265_);
v___f_268_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg___closed__0));
v___x_269_ = lean_nat_mul(v_S_264_, v_S_264_);
lean_dec(v_S_264_);
v___x_270_ = l_Fin_addCases___redArg(v___x_269_, v___f_267_, v___f_268_, v_i_266_);
lean_dec(v___x_269_);
return v___x_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0(lean_object* v_S_271_, lean_object* v_T_272_, lean_object* v_G_273_, lean_object* v_i_274_){
_start:
{
lean_object* v___x_275_; 
v___x_275_ = lp_TensorEngine_TensorEngine_Blocks_trMom0___redArg(v_S_271_, v_G_273_, v_i_274_);
return v___x_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_trMom0___boxed(lean_object* v_S_276_, lean_object* v_T_277_, lean_object* v_G_278_, lean_object* v_i_279_){
_start:
{
lean_object* v_res_280_; 
v_res_280_ = lp_TensorEngine_TensorEngine_Blocks_trMom0(v_S_276_, v_T_277_, v_G_278_, v_i_279_);
lean_dec(v_T_277_);
return v_res_280_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Backward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Stat(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Train(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Stat(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
