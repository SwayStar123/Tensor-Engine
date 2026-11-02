// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RandStream
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.GqaWit public import TensorEngine.Proofs.Blocks.Train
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
lean_object* lean_nat_shiftr(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(lean_object*, lean_object*);
uint8_t lp_mathlib_Sigma_instDecidableEqSigma___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_image___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_product___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Rs___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Rs(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ipv___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ipv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqOf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqOf___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ppOf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ppOf___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_xs___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_xs___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_selIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Rs___redArg(lean_object* v_dh_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_2_, v_dh_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Rs(lean_object* v_dh_4_, lean_object* v_hdh_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_6_ = lean_unsigned_to_nat(2u);
v___x_7_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_6_, v_dh_4_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ipv___lam__0(lean_object* v_a_8_, lean_object* v_b_9_, lean_object* v_i_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___f_13_; 
lean_inc(v_i_10_);
v___x_11_ = lean_apply_1(v_a_8_, v_i_10_);
v___x_12_ = lean_apply_1(v_b_9_, v_i_10_);
v___f_13_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_13_, 0, v___x_11_);
lean_closure_set(v___f_13_, 1, v___x_12_);
return v___f_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ipv(lean_object* v_n_14_, lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
lean_object* v___f_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___f_17_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_ipv___lam__0), 3, 2);
lean_closure_set(v___f_17_, 0, v_a_15_);
lean_closure_set(v___f_17_, 1, v_b_16_);
v___x_18_ = l_List_finRange(v_n_14_);
v___x_19_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_18_, v___f_17_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqOf(lean_object* v_r_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_21_ = lean_unsigned_to_nat(1u);
v___x_22_ = lean_nat_shiftr(v_r_20_, v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mqOf___boxed(lean_object* v_r_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Blocks_mqOf(v_r_23_);
lean_dec(v_r_23_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ppOf(lean_object* v_r_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_unsigned_to_nat(2u);
v___x_27_ = lean_nat_mod(v_r_25_, v___x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ppOf___boxed(lean_object* v_r_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Blocks_ppOf(v_r_28_);
lean_dec(v_r_28_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg(lean_object* v_u_30_, lean_object* v_rb_31_, lean_object* v_a_32_){
_start:
{
lean_object* v_fst_33_; lean_object* v_snd_34_; lean_object* v_fst_35_; lean_object* v_snd_36_; lean_object* v___x_37_; uint8_t v___x_38_; 
v_fst_33_ = lean_ctor_get(v_a_32_, 0);
lean_inc(v_fst_33_);
v_snd_34_ = lean_ctor_get(v_a_32_, 1);
lean_inc(v_snd_34_);
lean_dec_ref(v_a_32_);
v_fst_35_ = lean_ctor_get(v_rb_31_, 0);
v_snd_36_ = lean_ctor_get(v_rb_31_, 1);
v___x_37_ = lp_TensorEngine_TensorEngine_Blocks_mqOf(v_fst_35_);
v___x_38_ = lean_nat_dec_eq(v_fst_33_, v___x_37_);
lean_dec(v___x_37_);
lean_dec(v_fst_33_);
if (v___x_38_ == 0)
{
lean_object* v___x_39_; 
lean_dec(v_snd_34_);
lean_dec(v_u_30_);
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_39_;
}
else
{
lean_object* v_fst_40_; lean_object* v_snd_41_; uint8_t v___x_42_; 
v_fst_40_ = lean_ctor_get(v_snd_34_, 0);
lean_inc(v_fst_40_);
v_snd_41_ = lean_ctor_get(v_snd_34_, 1);
lean_inc(v_snd_41_);
lean_dec(v_snd_34_);
v___x_42_ = lean_nat_dec_eq(v_fst_40_, v_snd_36_);
lean_dec(v_fst_40_);
if (v___x_42_ == 0)
{
lean_object* v___x_43_; 
lean_dec(v_snd_41_);
lean_dec(v_u_30_);
v___x_43_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_43_;
}
else
{
lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_44_ = lp_TensorEngine_TensorEngine_Blocks_ppOf(v_fst_35_);
v___x_45_ = lean_apply_2(v_u_30_, v___x_44_, v_snd_41_);
return v___x_45_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg___boxed(lean_object* v_u_46_, lean_object* v_rb_47_, lean_object* v_a_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg(v_u_46_, v_rb_47_, v_a_48_);
lean_dec_ref(v_rb_47_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam(lean_object* v_dh_50_, lean_object* v_n_51_, lean_object* v_u_52_, lean_object* v_rb_53_, lean_object* v_a_54_){
_start:
{
lean_object* v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg(v_u_52_, v_rb_53_, v_a_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zetaFam___boxed(lean_object* v_dh_56_, lean_object* v_n_57_, lean_object* v_u_58_, lean_object* v_rb_59_, lean_object* v_a_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Blocks_zetaFam(v_dh_56_, v_n_57_, v_u_58_, v_rb_59_, v_a_60_);
lean_dec_ref(v_rb_59_);
lean_dec(v_n_57_);
lean_dec(v_dh_56_);
return v_res_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0(lean_object* v_u_62_, lean_object* v_rb_63_, lean_object* v_Z_64_, lean_object* v_a_65_){
_start:
{
lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___f_68_; 
lean_inc_ref(v_a_65_);
v___x_66_ = lp_TensorEngine_TensorEngine_Blocks_zetaFam___redArg(v_u_62_, v_rb_63_, v_a_65_);
v___x_67_ = lean_apply_1(v_Z_64_, v_a_65_);
v___f_68_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_68_, 0, v___x_66_);
lean_closure_set(v___f_68_, 1, v___x_67_);
return v___f_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0___boxed(lean_object* v_u_69_, lean_object* v_rb_70_, lean_object* v_Z_71_, lean_object* v_a_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0(v_u_69_, v_rb_70_, v_Z_71_, v_a_72_);
lean_dec_ref(v_rb_70_);
return v_res_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_74_ = lean_unsigned_to_nat(2u);
v___x_75_ = l_List_finRange(v___x_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_zeta(lean_object* v_dh_76_, lean_object* v_n_77_, lean_object* v_u_78_, lean_object* v_Z_79_, lean_object* v_rb_80_){
_start:
{
lean_object* v___f_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___f_81_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_zeta___lam__0___boxed), 4, 3);
lean_closure_set(v___f_81_, 0, v_u_78_);
lean_closure_set(v___f_81_, 1, v_rb_80_);
lean_closure_set(v___f_81_, 2, v_Z_79_);
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0, &lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_zeta___closed__0);
v___x_83_ = l_List_finRange(v_dh_76_);
v___x_84_ = l_List_finRange(v_n_77_);
v___x_85_ = lp_mathlib_Multiset_product___redArg(v___x_83_, v___x_84_);
v___x_86_ = lp_mathlib_Multiset_product___redArg(v___x_82_, v___x_85_);
v___x_87_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_86_, v___f_81_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_88_ = lean_unsigned_to_nat(2u);
v___x_89_ = lean_unsigned_to_nat(0u);
v___x_90_ = lean_nat_mod(v___x_89_, v___x_88_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_91_ = lean_unsigned_to_nat(4u);
v___x_92_ = lean_unsigned_to_nat(0u);
v___x_93_ = lean_nat_mod(v___x_92_, v___x_91_);
return v___x_93_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_94_ = lean_unsigned_to_nat(4u);
v___x_95_ = lean_unsigned_to_nat(1u);
v___x_96_ = lean_nat_mod(v___x_95_, v___x_94_);
return v___x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0(lean_object* v_00_u03b6_97_, lean_object* v_c10_98_, lean_object* v_c11_99_, lean_object* v_c00_100_, lean_object* v_p_101_, lean_object* v_b_102_){
_start:
{
lean_object* v___x_103_; uint8_t v___x_104_; 
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0);
v___x_104_ = lean_nat_dec_eq(v_p_101_, v___x_103_);
if (v___x_104_ == 0)
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___f_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___f_112_; lean_object* v___f_113_; 
lean_dec(v_c00_100_);
v___x_105_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1);
lean_inc(v_b_102_);
v___x_106_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_106_, 0, v___x_105_);
lean_ctor_set(v___x_106_, 1, v_b_102_);
lean_inc(v_00_u03b6_97_);
v___x_107_ = lean_apply_1(v_00_u03b6_97_, v___x_106_);
v___f_108_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_108_, 0, v_c10_98_);
lean_closure_set(v___f_108_, 1, v___x_107_);
v___x_109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__2);
v___x_110_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_110_, 0, v___x_109_);
lean_ctor_set(v___x_110_, 1, v_b_102_);
v___x_111_ = lean_apply_1(v_00_u03b6_97_, v___x_110_);
v___f_112_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_112_, 0, v_c11_99_);
lean_closure_set(v___f_112_, 1, v___x_111_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_113_, 0, v___f_108_);
lean_closure_set(v___f_113_, 1, v___f_112_);
return v___f_113_;
}
else
{
lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___f_117_; 
lean_dec(v_c11_99_);
lean_dec(v_c10_98_);
v___x_114_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__1);
v___x_115_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_115_, 0, v___x_114_);
lean_ctor_set(v___x_115_, 1, v_b_102_);
v___x_116_ = lean_apply_1(v_00_u03b6_97_, v___x_115_);
v___f_117_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_117_, 0, v_c00_100_);
lean_closure_set(v___f_117_, 1, v___x_116_);
return v___f_117_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___boxed(lean_object* v_00_u03b6_118_, lean_object* v_c10_119_, lean_object* v_c11_120_, lean_object* v_c00_121_, lean_object* v_p_122_, lean_object* v_b_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0(v_00_u03b6_118_, v_c10_119_, v_c11_120_, v_c00_121_, v_p_122_, v_b_123_);
lean_dec(v_p_122_);
return v_res_124_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0(void){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_125_ = lean_unsigned_to_nat(4u);
v___x_126_ = lean_unsigned_to_nat(2u);
v___x_127_ = lean_nat_mod(v___x_126_, v___x_125_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_128_ = lean_unsigned_to_nat(4u);
v___x_129_ = lean_unsigned_to_nat(3u);
v___x_130_ = lean_nat_mod(v___x_129_, v___x_128_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1(lean_object* v_00_u03b6_131_, lean_object* v_c10_132_, lean_object* v_c11_133_, lean_object* v_c00_134_, lean_object* v_p_135_, lean_object* v_b_136_){
_start:
{
lean_object* v___x_137_; uint8_t v___x_138_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0);
v___x_138_ = lean_nat_dec_eq(v_p_135_, v___x_137_);
if (v___x_138_ == 0)
{
lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___f_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___f_146_; lean_object* v___f_147_; 
lean_dec(v_c00_134_);
v___x_139_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0);
lean_inc(v_b_136_);
v___x_140_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_140_, 0, v___x_139_);
lean_ctor_set(v___x_140_, 1, v_b_136_);
lean_inc(v_00_u03b6_131_);
v___x_141_ = lean_apply_1(v_00_u03b6_131_, v___x_140_);
v___f_142_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_142_, 0, v_c10_132_);
lean_closure_set(v___f_142_, 1, v___x_141_);
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__1);
v___x_144_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_144_, 0, v___x_143_);
lean_ctor_set(v___x_144_, 1, v_b_136_);
v___x_145_ = lean_apply_1(v_00_u03b6_131_, v___x_144_);
v___f_146_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_146_, 0, v_c11_133_);
lean_closure_set(v___f_146_, 1, v___x_145_);
v___f_147_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_147_, 0, v___f_142_);
lean_closure_set(v___f_147_, 1, v___f_146_);
return v___f_147_;
}
else
{
lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___f_151_; 
lean_dec(v_c11_133_);
lean_dec(v_c10_132_);
v___x_148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___closed__0);
v___x_149_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_149_, 0, v___x_148_);
lean_ctor_set(v___x_149_, 1, v_b_136_);
v___x_150_ = lean_apply_1(v_00_u03b6_131_, v___x_149_);
v___f_151_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_151_, 0, v_c00_134_);
lean_closure_set(v___f_151_, 1, v___x_150_);
return v___f_151_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___boxed(lean_object* v_00_u03b6_152_, lean_object* v_c10_153_, lean_object* v_c11_154_, lean_object* v_c00_155_, lean_object* v_p_156_, lean_object* v_b_157_){
_start:
{
lean_object* v_res_158_; 
v_res_158_ = lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1(v_00_u03b6_152_, v_c10_153_, v_c11_154_, v_c00_155_, v_p_156_, v_b_157_);
lean_dec(v_p_156_);
return v_res_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___redArg(lean_object* v_c00_159_, lean_object* v_c10_160_, lean_object* v_c11_161_, lean_object* v_00_u03b6_162_){
_start:
{
lean_object* v___f_163_; lean_object* v___f_164_; lean_object* v___x_165_; 
lean_inc(v_c00_159_);
lean_inc(v_c11_161_);
lean_inc(v_c10_160_);
lean_inc(v_00_u03b6_162_);
v___f_163_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___boxed), 6, 4);
lean_closure_set(v___f_163_, 0, v_00_u03b6_162_);
lean_closure_set(v___f_163_, 1, v_c10_160_);
lean_closure_set(v___f_163_, 2, v_c11_161_);
lean_closure_set(v___f_163_, 3, v_c00_159_);
v___f_164_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__1___boxed), 6, 4);
lean_closure_set(v___f_164_, 0, v_00_u03b6_162_);
lean_closure_set(v___f_164_, 1, v_c10_160_);
lean_closure_set(v___f_164_, 2, v_c11_161_);
lean_closure_set(v___f_164_, 3, v_c00_159_);
v___x_165_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_165_, 0, v___f_163_);
lean_ctor_set(v___x_165_, 1, v___f_164_);
return v___x_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm(lean_object* v_dh_166_, lean_object* v_c00_167_, lean_object* v_c10_168_, lean_object* v_c11_169_, lean_object* v_00_u03b6_170_){
_start:
{
lean_object* v___x_171_; 
v___x_171_ = lp_TensorEngine_TensorEngine_Blocks_asm___redArg(v_c00_167_, v_c10_168_, v_c11_169_, v_00_u03b6_170_);
return v___x_171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_asm___boxed(lean_object* v_dh_172_, lean_object* v_c00_173_, lean_object* v_c10_174_, lean_object* v_c11_175_, lean_object* v_00_u03b6_176_){
_start:
{
lean_object* v_res_177_; 
v_res_177_ = lp_TensorEngine_TensorEngine_Blocks_asm(v_dh_172_, v_c00_173_, v_c10_174_, v_c11_175_, v_00_u03b6_176_);
lean_dec(v_dh_172_);
return v_res_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ___redArg(lean_object* v_dh_178_, lean_object* v_j_179_, lean_object* v_x_180_){
_start:
{
lean_object* v_fst_181_; lean_object* v_snd_182_; lean_object* v___x_184_; uint8_t v_isShared_185_; uint8_t v_isSharedCheck_246_; 
v_fst_181_ = lean_ctor_get(v_x_180_, 0);
v_snd_182_ = lean_ctor_get(v_x_180_, 1);
v_isSharedCheck_246_ = !lean_is_exclusive(v_x_180_);
if (v_isSharedCheck_246_ == 0)
{
v___x_184_ = v_x_180_;
v_isShared_185_ = v_isSharedCheck_246_;
goto v_resetjp_183_;
}
else
{
lean_inc(v_snd_182_);
lean_inc(v_fst_181_);
lean_dec(v_x_180_);
v___x_184_ = lean_box(0);
v_isShared_185_ = v_isSharedCheck_246_;
goto v_resetjp_183_;
}
v_resetjp_183_:
{
lean_object* v___x_186_; lean_object* v___x_187_; uint8_t v___x_188_; 
v___x_186_ = lean_unsigned_to_nat(2u);
v___x_187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0);
v___x_188_ = lean_nat_dec_eq(v_fst_181_, v___x_187_);
lean_dec(v_fst_181_);
if (v___x_188_ == 0)
{
lean_object* v___x_189_; lean_object* v_dO_190_; lean_object* v_mat_191_; lean_object* v_fst_192_; lean_object* v_snd_193_; lean_object* v___x_195_; uint8_t v_isShared_196_; uint8_t v_isSharedCheck_217_; 
v___x_189_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_186_, v_dh_178_);
v_dO_190_ = lean_ctor_get(v___x_189_, 1);
lean_inc_ref(v_dO_190_);
v_mat_191_ = lean_ctor_get(v___x_189_, 3);
lean_inc_ref(v_mat_191_);
lean_dec_ref(v___x_189_);
v_fst_192_ = lean_ctor_get(v_snd_182_, 0);
v_snd_193_ = lean_ctor_get(v_snd_182_, 1);
v_isSharedCheck_217_ = !lean_is_exclusive(v_snd_182_);
if (v_isSharedCheck_217_ == 0)
{
v___x_195_ = v_snd_182_;
v_isShared_196_ = v_isSharedCheck_217_;
goto v_resetjp_194_;
}
else
{
lean_inc(v_snd_193_);
lean_inc(v_fst_192_);
lean_dec(v_snd_182_);
v___x_195_ = lean_box(0);
v_isShared_196_ = v_isSharedCheck_217_;
goto v_resetjp_194_;
}
v_resetjp_194_:
{
lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v_toFun_201_; lean_object* v___x_203_; uint8_t v_isShared_204_; uint8_t v_isSharedCheck_215_; 
v___x_197_ = lean_unsigned_to_nat(4u);
v___x_198_ = lean_apply_1(v_mat_191_, v___x_197_);
lean_inc(v___x_198_);
v___x_199_ = lean_apply_1(v_dO_190_, v___x_198_);
v___x_200_ = lp_mathlib_finProdFinEquiv___redArg(v___x_199_);
v_toFun_201_ = lean_ctor_get(v___x_200_, 0);
v_isSharedCheck_215_ = !lean_is_exclusive(v___x_200_);
if (v_isSharedCheck_215_ == 0)
{
lean_object* v_unused_216_; 
v_unused_216_ = lean_ctor_get(v___x_200_, 1);
lean_dec(v_unused_216_);
v___x_203_ = v___x_200_;
v_isShared_204_ = v_isSharedCheck_215_;
goto v_resetjp_202_;
}
else
{
lean_inc(v_toFun_201_);
lean_dec(v___x_200_);
v___x_203_ = lean_box(0);
v_isShared_204_ = v_isSharedCheck_215_;
goto v_resetjp_202_;
}
v_resetjp_202_:
{
lean_object* v___x_206_; 
if (v_isShared_196_ == 0)
{
lean_ctor_set(v___x_195_, 1, v_fst_192_);
lean_ctor_set(v___x_195_, 0, v_j_179_);
v___x_206_ = v___x_195_;
goto v_reusejp_205_;
}
else
{
lean_object* v_reuseFailAlloc_214_; 
v_reuseFailAlloc_214_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_214_, 0, v_j_179_);
lean_ctor_set(v_reuseFailAlloc_214_, 1, v_fst_192_);
v___x_206_ = v_reuseFailAlloc_214_;
goto v_reusejp_205_;
}
v_reusejp_205_:
{
lean_object* v___x_207_; lean_object* v___x_209_; 
v___x_207_ = lean_apply_1(v_toFun_201_, v___x_206_);
if (v_isShared_185_ == 0)
{
lean_ctor_set(v___x_184_, 1, v_snd_193_);
lean_ctor_set(v___x_184_, 0, v___x_207_);
v___x_209_ = v___x_184_;
goto v_reusejp_208_;
}
else
{
lean_object* v_reuseFailAlloc_213_; 
v_reuseFailAlloc_213_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_213_, 0, v___x_207_);
lean_ctor_set(v_reuseFailAlloc_213_, 1, v_snd_193_);
v___x_209_ = v_reuseFailAlloc_213_;
goto v_reusejp_208_;
}
v_reusejp_208_:
{
lean_object* v___x_211_; 
if (v_isShared_204_ == 0)
{
lean_ctor_set(v___x_203_, 1, v___x_209_);
lean_ctor_set(v___x_203_, 0, v___x_198_);
v___x_211_ = v___x_203_;
goto v_reusejp_210_;
}
else
{
lean_object* v_reuseFailAlloc_212_; 
v_reuseFailAlloc_212_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_212_, 0, v___x_198_);
lean_ctor_set(v_reuseFailAlloc_212_, 1, v___x_209_);
v___x_211_ = v_reuseFailAlloc_212_;
goto v_reusejp_210_;
}
v_reusejp_210_:
{
return v___x_211_;
}
}
}
}
}
}
else
{
lean_object* v___x_218_; lean_object* v_dO_219_; lean_object* v_mat_220_; lean_object* v_fst_221_; lean_object* v_snd_222_; lean_object* v___x_224_; uint8_t v_isShared_225_; uint8_t v_isSharedCheck_245_; 
v___x_218_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_186_, v_dh_178_);
v_dO_219_ = lean_ctor_get(v___x_218_, 1);
lean_inc_ref(v_dO_219_);
v_mat_220_ = lean_ctor_get(v___x_218_, 3);
lean_inc_ref(v_mat_220_);
lean_dec_ref(v___x_218_);
v_fst_221_ = lean_ctor_get(v_snd_182_, 0);
v_snd_222_ = lean_ctor_get(v_snd_182_, 1);
v_isSharedCheck_245_ = !lean_is_exclusive(v_snd_182_);
if (v_isSharedCheck_245_ == 0)
{
v___x_224_ = v_snd_182_;
v_isShared_225_ = v_isSharedCheck_245_;
goto v_resetjp_223_;
}
else
{
lean_inc(v_snd_222_);
lean_inc(v_fst_221_);
lean_dec(v_snd_182_);
v___x_224_ = lean_box(0);
v_isShared_225_ = v_isSharedCheck_245_;
goto v_resetjp_223_;
}
v_resetjp_223_:
{
lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v_toFun_229_; lean_object* v___x_231_; uint8_t v_isShared_232_; uint8_t v_isSharedCheck_243_; 
v___x_226_ = lean_apply_1(v_mat_220_, v___x_186_);
lean_inc(v___x_226_);
v___x_227_ = lean_apply_1(v_dO_219_, v___x_226_);
v___x_228_ = lp_mathlib_finProdFinEquiv___redArg(v___x_227_);
v_toFun_229_ = lean_ctor_get(v___x_228_, 0);
v_isSharedCheck_243_ = !lean_is_exclusive(v___x_228_);
if (v_isSharedCheck_243_ == 0)
{
lean_object* v_unused_244_; 
v_unused_244_ = lean_ctor_get(v___x_228_, 1);
lean_dec(v_unused_244_);
v___x_231_ = v___x_228_;
v_isShared_232_ = v_isSharedCheck_243_;
goto v_resetjp_230_;
}
else
{
lean_inc(v_toFun_229_);
lean_dec(v___x_228_);
v___x_231_ = lean_box(0);
v_isShared_232_ = v_isSharedCheck_243_;
goto v_resetjp_230_;
}
v_resetjp_230_:
{
lean_object* v___x_234_; 
if (v_isShared_225_ == 0)
{
lean_ctor_set(v___x_224_, 1, v_fst_221_);
lean_ctor_set(v___x_224_, 0, v_j_179_);
v___x_234_ = v___x_224_;
goto v_reusejp_233_;
}
else
{
lean_object* v_reuseFailAlloc_242_; 
v_reuseFailAlloc_242_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_242_, 0, v_j_179_);
lean_ctor_set(v_reuseFailAlloc_242_, 1, v_fst_221_);
v___x_234_ = v_reuseFailAlloc_242_;
goto v_reusejp_233_;
}
v_reusejp_233_:
{
lean_object* v___x_235_; lean_object* v___x_237_; 
v___x_235_ = lean_apply_1(v_toFun_229_, v___x_234_);
if (v_isShared_185_ == 0)
{
lean_ctor_set(v___x_184_, 1, v_snd_222_);
lean_ctor_set(v___x_184_, 0, v___x_235_);
v___x_237_ = v___x_184_;
goto v_reusejp_236_;
}
else
{
lean_object* v_reuseFailAlloc_241_; 
v_reuseFailAlloc_241_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_241_, 0, v___x_235_);
lean_ctor_set(v_reuseFailAlloc_241_, 1, v_snd_222_);
v___x_237_ = v_reuseFailAlloc_241_;
goto v_reusejp_236_;
}
v_reusejp_236_:
{
lean_object* v___x_239_; 
if (v_isShared_232_ == 0)
{
lean_ctor_set(v___x_231_, 1, v___x_237_);
lean_ctor_set(v___x_231_, 0, v___x_226_);
v___x_239_ = v___x_231_;
goto v_reusejp_238_;
}
else
{
lean_object* v_reuseFailAlloc_240_; 
v_reuseFailAlloc_240_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_240_, 0, v___x_226_);
lean_ctor_set(v_reuseFailAlloc_240_, 1, v___x_237_);
v___x_239_ = v_reuseFailAlloc_240_;
goto v_reusejp_238_;
}
v_reusejp_238_:
{
return v___x_239_;
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ(lean_object* v_dh_247_, lean_object* v_hdh_248_, lean_object* v_m_249_, lean_object* v_j_250_, lean_object* v_x_251_){
_start:
{
lean_object* v___x_252_; 
v___x_252_ = lp_TensorEngine_TensorEngine_Blocks_idxZ___redArg(v_dh_247_, v_j_250_, v_x_251_);
return v___x_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_idxZ___boxed(lean_object* v_dh_253_, lean_object* v_hdh_254_, lean_object* v_m_255_, lean_object* v_j_256_, lean_object* v_x_257_){
_start:
{
lean_object* v_res_258_; 
v_res_258_ = lp_TensorEngine_TensorEngine_Blocks_idxZ(v_dh_253_, v_hdh_254_, v_m_255_, v_j_256_, v_x_257_);
lean_dec(v_m_255_);
return v_res_258_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0(lean_object* v___x_259_, lean_object* v_m_260_, lean_object* v_a_261_, lean_object* v_a_262_, lean_object* v_b_263_){
_start:
{
lean_object* v_dO_264_; lean_object* v_dI_265_; lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; uint8_t v___x_272_; 
v_dO_264_ = lean_ctor_get(v___x_259_, 1);
lean_inc_ref(v_dO_264_);
v_dI_265_ = lean_ctor_get(v___x_259_, 2);
lean_inc_ref(v_dI_265_);
lean_dec_ref(v___x_259_);
lean_inc(v_a_261_);
v___x_266_ = lean_apply_1(v_dO_264_, v_a_261_);
v___x_267_ = lean_nat_mul(v_m_260_, v___x_266_);
lean_dec(v___x_266_);
v___x_268_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_268_, 0, v___x_267_);
v___x_269_ = lean_apply_1(v_dI_265_, v_a_261_);
v___x_270_ = lean_nat_mul(v_m_260_, v___x_269_);
lean_dec(v___x_269_);
v___x_271_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_271_, 0, v___x_270_);
v___x_272_ = l_instDecidableEqProd___redArg(v___x_268_, v___x_271_, v_a_262_, v_b_263_);
return v___x_272_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0___boxed(lean_object* v___x_273_, lean_object* v_m_274_, lean_object* v_a_275_, lean_object* v_a_276_, lean_object* v_b_277_){
_start:
{
uint8_t v_res_278_; lean_object* v_r_279_; 
v_res_278_ = lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0(v___x_273_, v_m_274_, v_a_275_, v_a_276_, v_b_277_);
lean_dec(v_m_274_);
v_r_279_ = lean_box(v_res_278_);
return v_r_279_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1(lean_object* v_dh_280_, lean_object* v_m_281_, lean_object* v_a_282_, lean_object* v_b_283_){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v_M_286_; lean_object* v___f_287_; lean_object* v___x_288_; uint8_t v___x_289_; 
v___x_284_ = lean_unsigned_to_nat(2u);
v___x_285_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_284_, v_dh_280_);
v_M_286_ = lean_ctor_get(v___x_285_, 0);
lean_inc(v_M_286_);
v___f_287_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__0___boxed), 5, 2);
lean_closure_set(v___f_287_, 0, v___x_285_);
lean_closure_set(v___f_287_, 1, v_m_281_);
v___x_288_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_288_, 0, v_M_286_);
v___x_289_ = lp_mathlib_Sigma_instDecidableEqSigma___redArg(v___x_288_, v___f_287_, v_a_282_, v_b_283_);
return v___x_289_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1___boxed(lean_object* v_dh_290_, lean_object* v_m_291_, lean_object* v_a_292_, lean_object* v_b_293_){
_start:
{
uint8_t v_res_294_; lean_object* v_r_295_; 
v_res_294_ = lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1(v_dh_290_, v_m_291_, v_a_292_, v_b_293_);
v_r_295_ = lean_box(v_res_294_);
return v_r_295_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__2(lean_object* v_dh_296_, lean_object* v_fst_297_, lean_object* v_snd_298_, lean_object* v_q_299_){
_start:
{
lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v_mat_302_; lean_object* v___x_303_; lean_object* v___x_304_; lean_object* v___x_305_; 
v___x_300_ = lean_unsigned_to_nat(2u);
v___x_301_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_300_, v_dh_296_);
v_mat_302_ = lean_ctor_get(v___x_301_, 3);
lean_inc_ref(v_mat_302_);
lean_dec_ref(v___x_301_);
v___x_303_ = lean_apply_1(v_mat_302_, v_fst_297_);
v___x_304_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_304_, 0, v_snd_298_);
lean_ctor_set(v___x_304_, 1, v_q_299_);
v___x_305_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_305_, 0, v___x_303_);
lean_ctor_set(v___x_305_, 1, v___x_304_);
return v___x_305_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset___redArg(lean_object* v_dh_306_, lean_object* v_m_307_, lean_object* v_j_308_, lean_object* v_x_309_){
_start:
{
if (lean_obj_tag(v_x_309_) == 0)
{
lean_object* v_val_310_; lean_object* v_fst_311_; lean_object* v_snd_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v_dI_315_; lean_object* v_mat_316_; lean_object* v___f_317_; lean_object* v___f_318_; lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; 
lean_dec(v_j_308_);
v_val_310_ = lean_ctor_get(v_x_309_, 0);
lean_inc(v_val_310_);
lean_dec_ref_known(v_x_309_, 1);
v_fst_311_ = lean_ctor_get(v_val_310_, 0);
lean_inc_n(v_fst_311_, 2);
v_snd_312_ = lean_ctor_get(v_val_310_, 1);
lean_inc(v_snd_312_);
lean_dec(v_val_310_);
v___x_313_ = lean_unsigned_to_nat(2u);
lean_inc_n(v_dh_306_, 2);
v___x_314_ = lp_TensorEngine_TensorEngine_Blocks_trainSpec___redArg(v___x_313_, v_dh_306_);
v_dI_315_ = lean_ctor_get(v___x_314_, 2);
lean_inc_ref(v_dI_315_);
v_mat_316_ = lean_ctor_get(v___x_314_, 3);
lean_inc_ref(v_mat_316_);
lean_dec_ref(v___x_314_);
lean_inc(v_m_307_);
v___f_317_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__1___boxed), 4, 2);
lean_closure_set(v___f_317_, 0, v_dh_306_);
lean_closure_set(v___f_317_, 1, v_m_307_);
v___f_318_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_Tset___redArg___lam__2), 4, 3);
lean_closure_set(v___f_318_, 0, v_dh_306_);
lean_closure_set(v___f_318_, 1, v_fst_311_);
lean_closure_set(v___f_318_, 2, v_snd_312_);
v___x_319_ = lean_apply_1(v_mat_316_, v_fst_311_);
v___x_320_ = lean_apply_1(v_dI_315_, v___x_319_);
v___x_321_ = lean_nat_mul(v_m_307_, v___x_320_);
lean_dec(v___x_320_);
lean_dec(v_m_307_);
v___x_322_ = l_List_finRange(v___x_321_);
v___x_323_ = lp_mathlib_Finset_image___redArg(v___f_317_, v___f_318_, v___x_322_);
return v___x_323_;
}
else
{
lean_object* v_val_324_; lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; 
lean_dec(v_m_307_);
v_val_324_ = lean_ctor_get(v_x_309_, 0);
lean_inc(v_val_324_);
lean_dec_ref_known(v_x_309_, 1);
v___x_325_ = lp_TensorEngine_TensorEngine_Blocks_idxZ___redArg(v_dh_306_, v_j_308_, v_val_324_);
v___x_326_ = lean_box(0);
v___x_327_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_327_, 0, v___x_325_);
lean_ctor_set(v___x_327_, 1, v___x_326_);
return v___x_327_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Tset(lean_object* v_dh_328_, lean_object* v_hdh_329_, lean_object* v_m_330_, lean_object* v_j_331_, lean_object* v_x_332_){
_start:
{
lean_object* v___x_333_; 
v___x_333_ = lp_TensorEngine_TensorEngine_Blocks_Tset___redArg(v_dh_328_, v_m_330_, v_j_331_, v_x_332_);
return v___x_333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter___redArg(lean_object* v_x_334_, lean_object* v_h__1_335_, lean_object* v_h__2_336_){
_start:
{
if (lean_obj_tag(v_x_334_) == 0)
{
lean_object* v_val_337_; lean_object* v_fst_338_; lean_object* v_snd_339_; lean_object* v___x_340_; 
lean_dec(v_h__2_336_);
v_val_337_ = lean_ctor_get(v_x_334_, 0);
lean_inc(v_val_337_);
lean_dec_ref_known(v_x_334_, 1);
v_fst_338_ = lean_ctor_get(v_val_337_, 0);
lean_inc(v_fst_338_);
v_snd_339_ = lean_ctor_get(v_val_337_, 1);
lean_inc(v_snd_339_);
lean_dec(v_val_337_);
v___x_340_ = lean_apply_2(v_h__1_335_, v_fst_338_, v_snd_339_);
return v___x_340_;
}
else
{
lean_object* v_val_341_; lean_object* v___x_342_; 
lean_dec(v_h__1_335_);
v_val_341_ = lean_ctor_get(v_x_334_, 0);
lean_inc(v_val_341_);
lean_dec_ref_known(v_x_334_, 1);
v___x_342_ = lean_apply_1(v_h__2_336_, v_val_341_);
return v___x_342_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter(lean_object* v_dh_343_, lean_object* v_m_344_, lean_object* v_motive_345_, lean_object* v_x_346_, lean_object* v_h__1_347_, lean_object* v_h__2_348_){
_start:
{
if (lean_obj_tag(v_x_346_) == 0)
{
lean_object* v_val_349_; lean_object* v_fst_350_; lean_object* v_snd_351_; lean_object* v___x_352_; 
lean_dec(v_h__2_348_);
v_val_349_ = lean_ctor_get(v_x_346_, 0);
lean_inc(v_val_349_);
lean_dec_ref_known(v_x_346_, 1);
v_fst_350_ = lean_ctor_get(v_val_349_, 0);
lean_inc(v_fst_350_);
v_snd_351_ = lean_ctor_get(v_val_349_, 1);
lean_inc(v_snd_351_);
lean_dec(v_val_349_);
v___x_352_ = lean_apply_2(v_h__1_347_, v_fst_350_, v_snd_351_);
return v___x_352_;
}
else
{
lean_object* v_val_353_; lean_object* v___x_354_; 
lean_dec(v_h__1_347_);
v_val_353_ = lean_ctor_get(v_x_346_, 0);
lean_inc(v_val_353_);
lean_dec_ref_known(v_x_346_, 1);
v___x_354_ = lean_apply_1(v_h__2_348_, v_val_353_);
return v___x_354_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter___boxed(lean_object* v_dh_355_, lean_object* v_m_356_, lean_object* v_motive_357_, lean_object* v_x_358_, lean_object* v_h__1_359_, lean_object* v_h__2_360_){
_start:
{
lean_object* v_res_361_; 
v_res_361_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandStream_0__TensorEngine_Blocks_Tset_match__1_splitter(v_dh_355_, v_m_356_, v_motive_357_, v_x_358_, v_h__1_359_, v_h__2_360_);
lean_dec(v_m_356_);
lean_dec(v_dh_355_);
return v_res_361_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__0(lean_object* v_X_362_, lean_object* v_i_363_){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
v___x_364_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_asm___redArg___lam__0___closed__0);
v___x_365_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_365_, 0, v___x_364_);
lean_ctor_set(v___x_365_, 1, v_i_363_);
v___x_366_ = lean_apply_1(v_X_362_, v___x_365_);
return v___x_366_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1(lean_object* v___y_367_, lean_object* v___y_368_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1___boxed(lean_object* v___y_369_, lean_object* v___y_370_){
_start:
{
lean_object* v_res_371_; 
v_res_371_ = lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__1(v___y_369_, v___y_370_);
lean_dec(v___y_370_);
lean_dec(v___y_369_);
return v_res_371_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2(lean_object* v___x_372_, lean_object* v_X_373_, lean_object* v_i_374_){
_start:
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_375_ = lean_unsigned_to_nat(2u);
v___x_376_ = lean_nat_mod(v___x_372_, v___x_375_);
v___x_377_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_377_, 0, v___x_376_);
lean_ctor_set(v___x_377_, 1, v_i_374_);
v___x_378_ = lean_apply_1(v_X_373_, v___x_377_);
return v___x_378_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2___boxed(lean_object* v___x_379_, lean_object* v_X_380_, lean_object* v_i_381_){
_start:
{
lean_object* v_res_382_; 
v_res_382_ = lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2(v___x_379_, v_X_380_, v_i_381_);
lean_dec(v___x_379_);
return v_res_382_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3(lean_object* v___f_383_, lean_object* v___f_384_, lean_object* v___y_385_, lean_object* v___y_386_){
_start:
{
lean_object* v___x_71__overap_387_; lean_object* v___x_388_; 
v___x_71__overap_387_ = l_Fin_cases___redArg(v___f_383_, v___f_384_, v___y_385_);
v___x_388_ = lean_apply_1(v___x_71__overap_387_, v___y_386_);
return v___x_388_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3___boxed(lean_object* v___f_389_, lean_object* v___f_390_, lean_object* v___y_391_, lean_object* v___y_392_){
_start:
{
lean_object* v_res_393_; 
v_res_393_ = lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3(v___f_389_, v___f_390_, v___y_391_, v___y_392_);
lean_dec(v___y_391_);
lean_dec(v___f_389_);
return v_res_393_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg(lean_object* v_X_395_, lean_object* v_a_396_, lean_object* v_a_397_){
_start:
{
lean_object* v___f_398_; lean_object* v___f_399_; lean_object* v___x_400_; lean_object* v___f_401_; lean_object* v___f_402_; lean_object* v___x_39__overap_403_; lean_object* v___x_404_; 
lean_inc(v_X_395_);
v___f_398_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__0), 2, 1);
lean_closure_set(v___f_398_, 0, v_X_395_);
v___f_399_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_xs___redArg___closed__0));
v___x_400_ = lean_unsigned_to_nat(1u);
v___f_401_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__2___boxed), 3, 2);
lean_closure_set(v___f_401_, 0, v___x_400_);
lean_closure_set(v___f_401_, 1, v_X_395_);
v___f_402_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_xs___redArg___lam__3___boxed), 4, 2);
lean_closure_set(v___f_402_, 0, v___f_401_);
lean_closure_set(v___f_402_, 1, v___f_399_);
v___x_39__overap_403_ = l_Fin_cases___redArg(v___f_398_, v___f_402_, v_a_396_);
lean_dec_ref(v___f_398_);
v___x_404_ = lean_apply_1(v___x_39__overap_403_, v_a_397_);
return v___x_404_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___redArg___boxed(lean_object* v_X_405_, lean_object* v_a_406_, lean_object* v_a_407_){
_start:
{
lean_object* v_res_408_; 
v_res_408_ = lp_TensorEngine_TensorEngine_Blocks_xs___redArg(v_X_405_, v_a_406_, v_a_407_);
lean_dec(v_a_406_);
return v_res_408_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs(lean_object* v_n_409_, lean_object* v_X_410_, lean_object* v_a_411_, lean_object* v_a_412_){
_start:
{
lean_object* v___x_413_; 
v___x_413_ = lp_TensorEngine_TensorEngine_Blocks_xs___redArg(v_X_410_, v_a_411_, v_a_412_);
return v___x_413_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xs___boxed(lean_object* v_n_414_, lean_object* v_X_415_, lean_object* v_a_416_, lean_object* v_a_417_){
_start:
{
lean_object* v_res_418_; 
v_res_418_ = lp_TensorEngine_TensorEngine_Blocks_xs(v_n_414_, v_X_415_, v_a_416_, v_a_417_);
lean_dec(v_a_416_);
lean_dec(v_n_414_);
return v_res_418_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0(lean_object* v_r_419_, lean_object* v_p_420_, lean_object* v_b_421_){
_start:
{
lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; 
v___x_422_ = lean_unsigned_to_nat(2u);
v___x_423_ = lean_nat_add(v___x_422_, v_p_420_);
v___x_424_ = lean_apply_2(v_r_419_, v___x_423_, v_b_421_);
return v___x_424_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0___boxed(lean_object* v_r_425_, lean_object* v_p_426_, lean_object* v_b_427_){
_start:
{
lean_object* v_res_428_; 
v_res_428_ = lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0(v_r_425_, v_p_426_, v_b_427_);
lean_dec(v_p_426_);
return v_res_428_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1(lean_object* v_r_429_, lean_object* v_p_430_, lean_object* v_b_431_){
_start:
{
lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; 
v___x_432_ = lean_unsigned_to_nat(4u);
v___x_433_ = lean_nat_add(v___x_432_, v_p_430_);
v___x_434_ = lean_apply_2(v_r_429_, v___x_433_, v_b_431_);
return v___x_434_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1___boxed(lean_object* v_r_435_, lean_object* v_p_436_, lean_object* v_b_437_){
_start:
{
lean_object* v_res_438_; 
v_res_438_ = lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1(v_r_435_, v_p_436_, v_b_437_);
lean_dec(v_p_436_);
return v_res_438_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg(lean_object* v_r_439_){
_start:
{
lean_object* v___f_440_; lean_object* v___f_441_; lean_object* v___x_442_; 
lean_inc(v_r_439_);
v___f_440_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_440_, 0, v_r_439_);
v___f_441_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg___lam__1___boxed), 3, 1);
lean_closure_set(v___f_441_, 0, v_r_439_);
v___x_442_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_442_, 0, v___f_440_);
lean_ctor_set(v___x_442_, 1, v___f_441_);
return v___x_442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows(lean_object* v_dh_443_, lean_object* v_r_444_){
_start:
{
lean_object* v___x_445_; 
v___x_445_ = lp_TensorEngine_TensorEngine_Blocks_qkRows___redArg(v_r_444_);
return v___x_445_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkRows___boxed(lean_object* v_dh_446_, lean_object* v_r_447_){
_start:
{
lean_object* v_res_448_; 
v_res_448_ = lp_TensorEngine_TensorEngine_Blocks_qkRows(v_dh_446_, v_r_447_);
lean_dec(v_dh_446_);
return v_res_448_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_selIdx(lean_object* v_dh_449_, lean_object* v_x_450_){
_start:
{
lean_object* v_fst_451_; lean_object* v_snd_452_; lean_object* v___x_454_; uint8_t v_isShared_455_; uint8_t v_isSharedCheck_462_; 
v_fst_451_ = lean_ctor_get(v_x_450_, 0);
v_snd_452_ = lean_ctor_get(v_x_450_, 1);
v_isSharedCheck_462_ = !lean_is_exclusive(v_x_450_);
if (v_isSharedCheck_462_ == 0)
{
v___x_454_ = v_x_450_;
v_isShared_455_ = v_isSharedCheck_462_;
goto v_resetjp_453_;
}
else
{
lean_inc(v_snd_452_);
lean_inc(v_fst_451_);
lean_dec(v_x_450_);
v___x_454_ = lean_box(0);
v_isShared_455_ = v_isSharedCheck_462_;
goto v_resetjp_453_;
}
v_resetjp_453_:
{
lean_object* v___x_456_; lean_object* v_toFun_457_; lean_object* v___x_459_; 
v___x_456_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_449_);
v_toFun_457_ = lean_ctor_get(v___x_456_, 0);
lean_inc(v_toFun_457_);
lean_dec_ref(v___x_456_);
if (v_isShared_455_ == 0)
{
v___x_459_ = v___x_454_;
goto v_reusejp_458_;
}
else
{
lean_object* v_reuseFailAlloc_461_; 
v_reuseFailAlloc_461_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_461_, 0, v_fst_451_);
lean_ctor_set(v_reuseFailAlloc_461_, 1, v_snd_452_);
v___x_459_ = v_reuseFailAlloc_461_;
goto v_reusejp_458_;
}
v_reusejp_458_:
{
lean_object* v___x_460_; 
v___x_460_ = lean_apply_1(v_toFun_457_, v___x_459_);
return v___x_460_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaWit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Train(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandStream(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaWit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Train(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
