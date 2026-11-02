// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Witness
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.Square public import TensorEngine.Proofs.Programs.K4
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_wblk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__3_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__4_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7___boxed, .m_arity = 5, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expW(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expW___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg___lam__0(lean_object* v_w_1_, lean_object* v_Wd_2_, lean_object* v___y_3_, lean_object* v___y_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_TensorEngine_TensorEngine_Blocks_wblk___redArg(v_Wd_2_, v_w_1_, v___y_3_, v___y_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg(lean_object* v_w_6_){
_start:
{
lean_object* v___f_7_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg___lam__0), 4, 1);
lean_closure_set(v___f_7_, 0, v_w_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin(lean_object* v_D_8_, lean_object* v_S_9_, lean_object* v_m_10_, lean_object* v_w_11_){
_start:
{
lean_object* v___f_12_; 
v___f_12_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wblkLin___redArg___lam__0), 4, 1);
lean_closure_set(v___f_12_, 0, v_w_11_);
return v___f_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wblkLin___boxed(lean_object* v_D_13_, lean_object* v_S_14_, lean_object* v_m_15_, lean_object* v_w_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Blocks_wblkLin(v_D_13_, v_S_14_, v_m_15_, v_w_16_);
lean_dec(v_m_15_);
lean_dec_ref(v_S_14_);
lean_dec(v_D_13_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__0(lean_object* v_d_18_, lean_object* v_w_19_, lean_object* v_a_20_, lean_object* v_b_21_){
_start:
{
lean_object* v___x_22_; lean_object* v_toFun_23_; lean_object* v_toFun_24_; lean_object* v___x_26_; uint8_t v_isShared_27_; uint8_t v_isSharedCheck_34_; 
v___x_22_ = lp_mathlib_finProdFinEquiv___redArg(v_d_18_);
v_toFun_23_ = lean_ctor_get(v___x_22_, 0);
lean_inc(v_toFun_23_);
v_toFun_24_ = lean_ctor_get(v___x_22_, 0);
v_isSharedCheck_34_ = !lean_is_exclusive(v___x_22_);
if (v_isSharedCheck_34_ == 0)
{
lean_object* v_unused_35_; 
v_unused_35_ = lean_ctor_get(v___x_22_, 1);
lean_dec(v_unused_35_);
v___x_26_ = v___x_22_;
v_isShared_27_ = v_isSharedCheck_34_;
goto v_resetjp_25_;
}
else
{
lean_inc(v_toFun_24_);
lean_dec(v___x_22_);
v___x_26_ = lean_box(0);
v_isShared_27_ = v_isSharedCheck_34_;
goto v_resetjp_25_;
}
v_resetjp_25_:
{
lean_object* v___x_29_; 
if (v_isShared_27_ == 0)
{
lean_ctor_set(v___x_26_, 1, v_a_20_);
lean_ctor_set(v___x_26_, 0, v_w_19_);
v___x_29_ = v___x_26_;
goto v_reusejp_28_;
}
else
{
lean_object* v_reuseFailAlloc_33_; 
v_reuseFailAlloc_33_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_33_, 0, v_w_19_);
lean_ctor_set(v_reuseFailAlloc_33_, 1, v_a_20_);
v___x_29_ = v_reuseFailAlloc_33_;
goto v_reusejp_28_;
}
v_reusejp_28_:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_30_ = lean_apply_1(v_toFun_23_, v___x_29_);
v___x_31_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_31_, 0, v___x_30_);
lean_ctor_set(v___x_31_, 1, v_b_21_);
v___x_32_ = lean_apply_1(v_toFun_24_, v___x_31_);
return v___x_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1(lean_object* v_d_36_, lean_object* v_x_37_){
_start:
{
lean_inc(v_d_36_);
return v_d_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1___boxed(lean_object* v_d_38_, lean_object* v_x_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1(v_d_38_, v_x_39_);
lean_dec(v_x_39_);
lean_dec(v_d_38_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2(lean_object* v_x_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2___boxed(lean_object* v_x_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__2(v_x_43_);
lean_dec(v_x_43_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3(lean_object* v_x_45_, lean_object* v_x_46_, lean_object* v_x_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3___boxed(lean_object* v_x_49_, lean_object* v_x_50_, lean_object* v_x_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__3(v_x_49_, v_x_50_, v_x_51_);
lean_dec(v_x_51_);
lean_dec(v_x_50_);
lean_dec(v_x_49_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4(lean_object* v___x_53_, lean_object* v_x_54_){
_start:
{
lean_inc(v___x_53_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4___boxed(lean_object* v___x_55_, lean_object* v_x_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__4(v___x_55_, v_x_56_);
lean_dec(v_x_56_);
lean_dec(v___x_55_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5(lean_object* v___x_58_, lean_object* v_x_59_){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_60_ = lean_unsigned_to_nat(0u);
v___x_61_ = lean_nat_mod(v___x_60_, v___x_58_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5___boxed(lean_object* v___x_62_, lean_object* v_x_63_){
_start:
{
lean_object* v_res_64_; 
v_res_64_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__5(v___x_62_, v_x_63_);
lean_dec(v_x_63_);
lean_dec(v___x_62_);
return v_res_64_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6(lean_object* v___x_65_, lean_object* v_k_66_){
_start:
{
uint8_t v___x_67_; 
v___x_67_ = lean_nat_dec_eq(v_k_66_, v___x_65_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6___boxed(lean_object* v___x_68_, lean_object* v_k_69_){
_start:
{
uint8_t v_res_70_; lean_object* v_r_71_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__6(v___x_68_, v_k_69_);
lean_dec(v_k_69_);
lean_dec(v___x_68_);
v_r_71_ = lean_box(v_res_70_);
return v_r_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7(lean_object* v___x_72_, lean_object* v_k_73_, lean_object* v_x_74_, lean_object* v_u_75_, lean_object* v_b_76_){
_start:
{
uint8_t v___x_77_; 
v___x_77_ = lean_nat_dec_eq(v_k_73_, v___x_72_);
if (v___x_77_ == 0)
{
lean_object* v___x_78_; uint8_t v___x_79_; 
lean_dec(v_b_76_);
lean_dec(v_u_75_);
v___x_78_ = lean_unsigned_to_nat(0u);
v___x_79_ = lean_nat_dec_eq(v_k_73_, v___x_78_);
if (v___x_79_ == 0)
{
lean_object* v___x_80_; 
v___x_80_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_80_;
}
else
{
lean_object* v___x_81_; 
v___x_81_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_81_;
}
}
else
{
lean_object* v___x_82_; uint8_t v___x_83_; 
v___x_82_ = lean_unsigned_to_nat(0u);
v___x_83_ = lean_nat_dec_lt(v___x_82_, v_k_73_);
if (v___x_83_ == 0)
{
lean_object* v___x_84_; 
lean_dec(v_b_76_);
lean_dec(v_u_75_);
v___x_84_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_84_;
}
else
{
lean_object* v___x_85_; 
v___x_85_ = lean_apply_2(v_u_75_, v___x_82_, v_b_76_);
return v___x_85_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7___boxed(lean_object* v___x_86_, lean_object* v_k_87_, lean_object* v_x_88_, lean_object* v_u_89_, lean_object* v_b_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__7(v___x_86_, v_k_87_, v_x_88_, v_u_89_, v_b_90_);
lean_dec(v_x_88_);
lean_dec(v_k_87_);
lean_dec(v___x_86_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg(lean_object* v_d_102_){
_start:
{
lean_object* v___f_103_; lean_object* v___f_104_; lean_object* v___f_105_; lean_object* v___f_106_; lean_object* v___x_107_; lean_object* v___f_108_; lean_object* v___f_109_; lean_object* v___f_110_; lean_object* v___f_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
lean_inc_n(v_d_102_, 2);
v___f_103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__0), 4, 1);
lean_closure_set(v___f_103_, 0, v_d_102_);
v___f_104_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_104_, 0, v_d_102_);
v___f_105_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__0));
v___f_106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__1));
v___x_107_ = lean_unsigned_to_nat(1u);
v___f_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__2));
v___f_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__3));
v___f_110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__4));
v___f_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__5));
v___x_112_ = lean_nat_mul(v_d_102_, v_d_102_);
lean_dec(v_d_102_);
v___x_113_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_113_, 0, v___x_107_);
lean_ctor_set(v___x_113_, 1, v___f_104_);
lean_ctor_set(v___x_113_, 2, v___f_108_);
lean_ctor_set(v___x_113_, 3, v___f_109_);
lean_ctor_set(v___x_113_, 4, v___f_110_);
lean_ctor_set(v___x_113_, 5, v___f_105_);
lean_ctor_set(v___x_113_, 6, v___f_111_);
lean_ctor_set(v___x_113_, 7, v___f_106_);
lean_ctor_set(v___x_113_, 8, v___x_112_);
lean_ctor_set(v___x_113_, 9, v___f_103_);
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expSpec(lean_object* v_d_114_, lean_object* v_hd_115_){
_start:
{
lean_object* v___f_116_; lean_object* v___f_117_; lean_object* v___f_118_; lean_object* v___f_119_; lean_object* v___x_120_; lean_object* v___f_121_; lean_object* v___f_122_; lean_object* v___f_123_; lean_object* v___f_124_; lean_object* v___x_125_; lean_object* v___x_126_; 
lean_inc_n(v_d_114_, 2);
v___f_116_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__0), 4, 1);
lean_closure_set(v___f_116_, 0, v_d_114_);
v___f_117_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_117_, 0, v_d_114_);
v___f_118_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__0));
v___f_119_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__1));
v___x_120_ = lean_unsigned_to_nat(1u);
v___f_121_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__2));
v___f_122_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__3));
v___f_123_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__4));
v___f_124_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_expSpec___redArg___closed__5));
v___x_125_ = lean_nat_mul(v_d_114_, v_d_114_);
lean_dec(v_d_114_);
v___x_126_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_126_, 0, v___x_120_);
lean_ctor_set(v___x_126_, 1, v___f_117_);
lean_ctor_set(v___x_126_, 2, v___f_121_);
lean_ctor_set(v___x_126_, 3, v___f_122_);
lean_ctor_set(v___x_126_, 4, v___f_123_);
lean_ctor_set(v___x_126_, 5, v___f_118_);
lean_ctor_set(v___x_126_, 6, v___f_124_);
lean_ctor_set(v___x_126_, 7, v___f_119_);
lean_ctor_set(v___x_126_, 8, v___x_125_);
lean_ctor_set(v___x_126_, 9, v___f_116_);
return v___x_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expW(lean_object* v_d_127_, lean_object* v_hd_128_){
_start:
{
lean_object* v___x_129_; 
v___x_129_ = lean_unsigned_to_nat(0u);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expW___boxed(lean_object* v_d_130_, lean_object* v_hd_131_){
_start:
{
lean_object* v_res_132_; 
v_res_132_ = lp_TensorEngine_TensorEngine_Blocks_expW(v_d_130_, v_hd_131_);
lean_dec(v_d_130_);
return v_res_132_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0(void){
_start:
{
lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; 
v___x_133_ = lean_unsigned_to_nat(2u);
v___x_134_ = lean_unsigned_to_nat(1u);
v___x_135_ = lean_nat_mod(v___x_134_, v___x_133_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest___redArg(lean_object* v_r_136_){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_expTest___redArg___closed__0);
v___x_138_ = lean_unsigned_to_nat(0u);
v___x_139_ = lean_apply_2(v_r_136_, v___x_137_, v___x_138_);
return v___x_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest(lean_object* v_d_140_, lean_object* v_hd_141_, lean_object* v_r_142_){
_start:
{
lean_object* v___x_143_; 
v___x_143_ = lp_TensorEngine_TensorEngine_Blocks_expTest___redArg(v_r_142_);
return v___x_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_expTest___boxed(lean_object* v_d_144_, lean_object* v_hd_145_, lean_object* v_r_146_){
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine_TensorEngine_Blocks_expTest(v_d_144_, v_hd_145_, v_r_146_);
lean_dec(v_d_144_);
return v_res_147_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Square(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_K4(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Witness(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Square(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_K4(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
