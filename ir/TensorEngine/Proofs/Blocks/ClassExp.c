// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.ClassExp
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.ClassZdot public import TensorEngine.Proofs.Blocks.Moe public import TensorEngine.Proofs.Composition3.ReuseMoments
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
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lp_mathlib_Sigma_instDecidableEqSigma___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_image___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__3_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaW(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaW___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_instDecidableEqFin___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaTest___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaTest(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__0(lean_object* v_d_1_, lean_object* v_w_2_, lean_object* v_a_3_, lean_object* v_b_4_){
_start:
{
lean_object* v___x_5_; lean_object* v_toFun_6_; lean_object* v_toFun_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_17_; 
v___x_5_ = lp_mathlib_finProdFinEquiv___redArg(v_d_1_);
v_toFun_6_ = lean_ctor_get(v___x_5_, 0);
lean_inc(v_toFun_6_);
v_toFun_7_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_17_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_17_ == 0)
{
lean_object* v_unused_18_; 
v_unused_18_ = lean_ctor_get(v___x_5_, 1);
lean_dec(v_unused_18_);
v___x_9_ = v___x_5_;
v_isShared_10_ = v_isSharedCheck_17_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_toFun_7_);
lean_dec(v___x_5_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_17_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___x_12_; 
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 1, v_a_3_);
lean_ctor_set(v___x_9_, 0, v_w_2_);
v___x_12_ = v___x_9_;
goto v_reusejp_11_;
}
else
{
lean_object* v_reuseFailAlloc_16_; 
v_reuseFailAlloc_16_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_16_, 0, v_w_2_);
lean_ctor_set(v_reuseFailAlloc_16_, 1, v_a_3_);
v___x_12_ = v_reuseFailAlloc_16_;
goto v_reusejp_11_;
}
v_reusejp_11_:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_apply_1(v_toFun_6_, v___x_12_);
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v___x_13_);
lean_ctor_set(v___x_14_, 1, v_b_4_);
v___x_15_ = lean_apply_1(v_toFun_7_, v___x_14_);
return v___x_15_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1(lean_object* v_d_19_, lean_object* v_x_20_){
_start:
{
lean_inc(v_d_19_);
return v_d_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1___boxed(lean_object* v_d_21_, lean_object* v_x_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1(v_d_21_, v_x_22_);
lean_dec(v_x_22_);
lean_dec(v_d_21_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2(lean_object* v_x_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2___boxed(lean_object* v_x_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__2(v_x_26_);
lean_dec(v_x_26_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3(lean_object* v_x_28_, lean_object* v_x_29_, lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3___boxed(lean_object* v_x_32_, lean_object* v_x_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__3(v_x_32_, v_x_33_, v_x_34_);
lean_dec(v_x_34_);
lean_dec(v_x_33_);
lean_dec(v_x_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4(lean_object* v___x_36_, lean_object* v_x_37_){
_start:
{
lean_inc(v___x_36_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4___boxed(lean_object* v___x_38_, lean_object* v_x_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__4(v___x_38_, v_x_39_);
lean_dec(v_x_39_);
lean_dec(v___x_38_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5(lean_object* v___x_41_, lean_object* v_x_42_){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_unsigned_to_nat(0u);
v___x_44_ = lean_nat_mod(v___x_43_, v___x_41_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5___boxed(lean_object* v___x_45_, lean_object* v_x_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__5(v___x_45_, v_x_46_);
lean_dec(v_x_46_);
lean_dec(v___x_45_);
return v_res_47_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6(lean_object* v___x_48_, lean_object* v_k_49_){
_start:
{
uint8_t v___x_50_; 
v___x_50_ = lean_nat_dec_eq(v_k_49_, v___x_48_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6___boxed(lean_object* v___x_51_, lean_object* v_k_52_){
_start:
{
uint8_t v_res_53_; lean_object* v_r_54_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__6(v___x_51_, v_k_52_);
lean_dec(v_k_52_);
lean_dec(v___x_51_);
v_r_54_ = lean_box(v_res_53_);
return v_r_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7(lean_object* v___x_55_, lean_object* v_d_56_, lean_object* v_act_57_, lean_object* v_k_58_, lean_object* v_x_59_, lean_object* v_u_60_, lean_object* v_b_61_){
_start:
{
uint8_t v___x_62_; 
v___x_62_ = lean_nat_dec_eq(v_k_58_, v___x_55_);
if (v___x_62_ == 0)
{
lean_object* v___x_63_; uint8_t v___x_64_; 
lean_dec(v_b_61_);
lean_dec(v_u_60_);
lean_dec(v_act_57_);
v___x_63_ = lean_unsigned_to_nat(0u);
v___x_64_ = lean_nat_dec_eq(v_k_58_, v___x_63_);
if (v___x_64_ == 0)
{
lean_object* v___x_65_; 
v___x_65_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_65_;
}
else
{
lean_object* v___x_66_; 
v___x_66_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_66_;
}
}
else
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_unsigned_to_nat(0u);
v___x_68_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_d_56_, v_k_58_, v_u_60_, v___x_67_, v_b_61_);
v___x_69_ = lean_apply_1(v_act_57_, v___x_68_);
return v___x_69_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7___boxed(lean_object* v___x_70_, lean_object* v_d_71_, lean_object* v_act_72_, lean_object* v_k_73_, lean_object* v_x_74_, lean_object* v_u_75_, lean_object* v_b_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7(v___x_70_, v_d_71_, v_act_72_, v_k_73_, v_x_74_, v_u_75_, v_b_76_);
lean_dec(v_x_74_);
lean_dec(v_k_73_);
lean_dec(v_d_71_);
lean_dec(v___x_70_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg(lean_object* v_d_86_, lean_object* v_act_87_){
_start:
{
lean_object* v___f_88_; lean_object* v___f_89_; lean_object* v___f_90_; lean_object* v___f_91_; lean_object* v___x_92_; lean_object* v___f_93_; lean_object* v___f_94_; lean_object* v___f_95_; lean_object* v___f_96_; lean_object* v___x_97_; lean_object* v___x_98_; 
lean_inc_n(v_d_86_, 3);
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__0), 4, 1);
lean_closure_set(v___f_88_, 0, v_d_86_);
v___f_89_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_89_, 0, v_d_86_);
v___f_90_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__0));
v___f_91_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__1));
v___x_92_ = lean_unsigned_to_nat(1u);
v___f_93_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__2));
v___f_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__3));
v___f_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__4));
v___f_96_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7___boxed), 7, 3);
lean_closure_set(v___f_96_, 0, v___x_92_);
lean_closure_set(v___f_96_, 1, v_d_86_);
lean_closure_set(v___f_96_, 2, v_act_87_);
v___x_97_ = lean_nat_mul(v_d_86_, v_d_86_);
lean_dec(v_d_86_);
v___x_98_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_98_, 0, v___x_92_);
lean_ctor_set(v___x_98_, 1, v___f_89_);
lean_ctor_set(v___x_98_, 2, v___f_93_);
lean_ctor_set(v___x_98_, 3, v___f_94_);
lean_ctor_set(v___x_98_, 4, v___f_95_);
lean_ctor_set(v___x_98_, 5, v___f_90_);
lean_ctor_set(v___x_98_, 6, v___f_96_);
lean_ctor_set(v___x_98_, 7, v___f_91_);
lean_ctor_set(v___x_98_, 8, v___x_97_);
lean_ctor_set(v___x_98_, 9, v___f_88_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expActSpec(lean_object* v_d_99_, lean_object* v_hd_100_, lean_object* v_act_101_){
_start:
{
lean_object* v___f_102_; lean_object* v___f_103_; lean_object* v___f_104_; lean_object* v___f_105_; lean_object* v___x_106_; lean_object* v___f_107_; lean_object* v___f_108_; lean_object* v___f_109_; lean_object* v___f_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
lean_inc_n(v_d_99_, 3);
v___f_102_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__0), 4, 1);
lean_closure_set(v___f_102_, 0, v_d_99_);
v___f_103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_103_, 0, v_d_99_);
v___f_104_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__0));
v___f_105_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__1));
v___x_106_ = lean_unsigned_to_nat(1u);
v___f_107_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__2));
v___f_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__3));
v___f_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___closed__4));
v___f_110_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expActSpec___redArg___lam__7___boxed), 7, 3);
lean_closure_set(v___f_110_, 0, v___x_106_);
lean_closure_set(v___f_110_, 1, v_d_99_);
lean_closure_set(v___f_110_, 2, v_act_101_);
v___x_111_ = lean_nat_mul(v_d_99_, v_d_99_);
lean_dec(v_d_99_);
v___x_112_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_112_, 0, v___x_106_);
lean_ctor_set(v___x_112_, 1, v___f_103_);
lean_ctor_set(v___x_112_, 2, v___f_107_);
lean_ctor_set(v___x_112_, 3, v___f_108_);
lean_ctor_set(v___x_112_, 4, v___f_109_);
lean_ctor_set(v___x_112_, 5, v___f_104_);
lean_ctor_set(v___x_112_, 6, v___f_110_);
lean_ctor_set(v___x_112_, 7, v___f_105_);
lean_ctor_set(v___x_112_, 8, v___x_111_);
lean_ctor_set(v___x_112_, 9, v___f_102_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaW(lean_object* v_d_113_, lean_object* v_hd_114_, lean_object* v_act_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lean_unsigned_to_nat(0u);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaW___boxed(lean_object* v_d_117_, lean_object* v_hd_118_, lean_object* v_act_119_){
_start:
{
lean_object* v_res_120_; 
v_res_120_ = lp_TensorEngine_TensorEngine_Blocks_eaW(v_d_117_, v_hd_118_, v_act_119_);
lean_dec(v_act_119_);
lean_dec(v_d_117_);
return v_res_120_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0(lean_object* v_m_121_, lean_object* v_d_122_, lean_object* v_a_123_, lean_object* v_a_124_, lean_object* v_b_125_){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; uint8_t v___x_129_; 
v___x_126_ = lean_nat_mul(v_m_121_, v_d_122_);
v___x_127_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_127_, 0, v___x_126_);
v___x_128_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_128_, 0, v_m_121_);
v___x_129_ = l_instDecidableEqProd___redArg(v___x_127_, v___x_128_, v_a_124_, v_b_125_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0___boxed(lean_object* v_m_130_, lean_object* v_d_131_, lean_object* v_a_132_, lean_object* v_a_133_, lean_object* v_b_134_){
_start:
{
uint8_t v_res_135_; lean_object* v_r_136_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0(v_m_130_, v_d_131_, v_a_132_, v_a_133_, v_b_134_);
lean_dec(v_a_132_);
lean_dec(v_d_131_);
v_r_136_ = lean_box(v_res_135_);
return v_r_136_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1(lean_object* v___f_139_, lean_object* v_a_140_, lean_object* v_b_141_){
_start:
{
lean_object* v___x_142_; uint8_t v___x_143_; 
v___x_142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___closed__0));
v___x_143_ = lp_mathlib_Sigma_instDecidableEqSigma___redArg(v___x_142_, v___f_139_, v_a_140_, v_b_141_);
return v___x_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___boxed(lean_object* v___f_144_, lean_object* v_a_145_, lean_object* v_b_146_){
_start:
{
uint8_t v_res_147_; lean_object* v_r_148_; 
v_res_147_ = lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1(v___f_144_, v_a_145_, v_b_146_);
v_r_148_ = lean_box(v_res_147_);
return v_r_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; 
v___x_149_ = lean_unsigned_to_nat(1u);
v___x_150_ = lp_mathlib_finProdFinEquiv___redArg(v___x_149_);
return v___x_150_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1(void){
_start:
{
lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_151_ = lean_unsigned_to_nat(1u);
v___x_152_ = lean_unsigned_to_nat(0u);
v___x_153_ = lean_nat_mod(v___x_152_, v___x_151_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2(lean_object* v_d_154_, lean_object* v_i_155_, lean_object* v_j_x27_156_){
_start:
{
lean_object* v___x_157_; lean_object* v_toFun_158_; lean_object* v___x_160_; uint8_t v_isShared_161_; uint8_t v_isSharedCheck_173_; 
v___x_157_ = lp_mathlib_finProdFinEquiv___redArg(v_d_154_);
v_toFun_158_ = lean_ctor_get(v___x_157_, 0);
v_isSharedCheck_173_ = !lean_is_exclusive(v___x_157_);
if (v_isSharedCheck_173_ == 0)
{
lean_object* v_unused_174_; 
v_unused_174_ = lean_ctor_get(v___x_157_, 1);
lean_dec(v_unused_174_);
v___x_160_ = v___x_157_;
v_isShared_161_ = v_isSharedCheck_173_;
goto v_resetjp_159_;
}
else
{
lean_inc(v_toFun_158_);
lean_dec(v___x_157_);
v___x_160_ = lean_box(0);
v_isShared_161_ = v_isSharedCheck_173_;
goto v_resetjp_159_;
}
v_resetjp_159_:
{
lean_object* v___x_162_; lean_object* v_toFun_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_168_; 
v___x_162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0, &lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__0);
v_toFun_163_ = lean_ctor_get(v___x_162_, 0);
v___x_164_ = lean_unsigned_to_nat(0u);
v___x_165_ = lean_apply_1(v_toFun_158_, v_i_155_);
v___x_166_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1, &lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2___closed__1);
if (v_isShared_161_ == 0)
{
lean_ctor_set(v___x_160_, 1, v___x_166_);
lean_ctor_set(v___x_160_, 0, v_j_x27_156_);
v___x_168_ = v___x_160_;
goto v_reusejp_167_;
}
else
{
lean_object* v_reuseFailAlloc_172_; 
v_reuseFailAlloc_172_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_172_, 0, v_j_x27_156_);
lean_ctor_set(v_reuseFailAlloc_172_, 1, v___x_166_);
v___x_168_ = v_reuseFailAlloc_172_;
goto v_reusejp_167_;
}
v_reusejp_167_:
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; 
lean_inc(v_toFun_163_);
v___x_169_ = lean_apply_1(v_toFun_163_, v___x_168_);
v___x_170_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_170_, 0, v___x_165_);
lean_ctor_set(v___x_170_, 1, v___x_169_);
v___x_171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_171_, 0, v___x_164_);
lean_ctor_set(v___x_171_, 1, v___x_170_);
return v___x_171_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___redArg(lean_object* v_d_175_, lean_object* v_m_176_, lean_object* v_i_177_){
_start:
{
lean_object* v___f_178_; lean_object* v___f_179_; lean_object* v___f_180_; lean_object* v___x_181_; lean_object* v___x_182_; 
lean_inc(v_d_175_);
lean_inc(v_m_176_);
v___f_178_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__0___boxed), 5, 2);
lean_closure_set(v___f_178_, 0, v_m_176_);
lean_closure_set(v___f_178_, 1, v_d_175_);
v___f_179_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__1___boxed), 3, 1);
lean_closure_set(v___f_179_, 0, v___f_178_);
v___f_180_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_eaT___redArg___lam__2), 3, 2);
lean_closure_set(v___f_180_, 0, v_d_175_);
lean_closure_set(v___f_180_, 1, v_i_177_);
v___x_181_ = l_List_finRange(v_m_176_);
v___x_182_ = lp_mathlib_Finset_image___redArg(v___f_179_, v___f_180_, v___x_181_);
return v___x_182_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT(lean_object* v_d_183_, lean_object* v_hd_184_, lean_object* v_act_185_, lean_object* v_m_186_, lean_object* v_i_187_){
_start:
{
lean_object* v___x_188_; 
v___x_188_ = lp_TensorEngine_TensorEngine_Blocks_eaT___redArg(v_d_183_, v_m_186_, v_i_187_);
return v___x_188_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaT___boxed(lean_object* v_d_189_, lean_object* v_hd_190_, lean_object* v_act_191_, lean_object* v_m_192_, lean_object* v_i_193_){
_start:
{
lean_object* v_res_194_; 
v_res_194_ = lp_TensorEngine_TensorEngine_Blocks_eaT(v_d_189_, v_hd_190_, v_act_191_, v_m_192_, v_i_193_);
lean_dec(v_act_191_);
return v_res_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaTest___lam__0(lean_object* v_v_195_, lean_object* v_act_196_, lean_object* v_a_197_){
_start:
{
lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___f_200_; 
v___x_198_ = lean_apply_1(v_v_195_, v_a_197_);
lean_inc(v___x_198_);
v___x_199_ = lean_apply_1(v_act_196_, v___x_198_);
v___f_200_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_200_, 0, v___x_199_);
lean_closure_set(v___f_200_, 1, v___x_198_);
return v___f_200_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_eaTest(lean_object* v_d_201_, lean_object* v_act_202_, lean_object* v_v_203_){
_start:
{
lean_object* v___f_204_; lean_object* v___x_205_; lean_object* v___x_206_; 
v___f_204_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_eaTest___lam__0), 3, 2);
lean_closure_set(v___f_204_, 0, v_v_203_);
lean_closure_set(v___f_204_, 1, v_act_202_);
v___x_205_ = l_List_finRange(v_d_201_);
v___x_206_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_205_, v___f_204_);
return v___x_206_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_ClassZdot(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Moe(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_ReuseMoments(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_ClassExp(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_ClassZdot(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Moe(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition3_ReuseMoments(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
