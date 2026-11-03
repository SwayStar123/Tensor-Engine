// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Resample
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_init___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_inp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_dot___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_dot(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_pg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_pg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_sg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_sg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_growP___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_growP___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_growP___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_growP___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_stG___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_stG___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls___redArg(lean_object* v_mat_1_, lean_object* v_tr_2_, lean_object* v_s_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_4_ = lean_unsigned_to_nat(2u);
lean_inc(v_s_3_);
v___x_5_ = lean_apply_1(v_mat_1_, v_s_3_);
v___x_6_ = lean_nat_mul(v___x_4_, v___x_5_);
lean_dec(v___x_5_);
v___x_7_ = lean_apply_1(v_tr_2_, v_s_3_);
v___x_8_ = lean_unbox(v___x_7_);
if (v___x_8_ == 0)
{
return v___x_6_;
}
else
{
lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(1u);
v___x_10_ = lean_nat_add(v___x_6_, v___x_9_);
lean_dec(v___x_6_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls(lean_object* v_M_11_, lean_object* v_mat_12_, lean_object* v_tr_13_, lean_object* v_s_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_12_, v_tr_13_, v_s_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_cls___boxed(lean_object* v_M_16_, lean_object* v_mat_17_, lean_object* v_tr_18_, lean_object* v_s_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_cls(v_M_16_, v_mat_17_, v_tr_18_, v_s_19_);
lean_dec(v_M_16_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___redArg(lean_object* v_w_21_){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_22_ = lean_unsigned_to_nat(2u);
v___x_23_ = lean_nat_mul(v___x_22_, v_w_21_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___redArg___boxed(lean_object* v_w_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Programs_fClass___redArg(v_w_24_);
lean_dec(v_w_24_);
return v_res_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass(lean_object* v_M_26_, lean_object* v_w_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_fClass___redArg(v_w_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_fClass___boxed(lean_object* v_M_29_, lean_object* v_w_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Programs_fClass(v_M_29_, v_w_30_);
lean_dec(v_w_30_);
lean_dec(v_M_29_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___redArg(lean_object* v_w_32_){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_33_ = lean_unsigned_to_nat(2u);
v___x_34_ = lean_nat_mul(v___x_33_, v_w_32_);
v___x_35_ = lean_unsigned_to_nat(1u);
v___x_36_ = lean_nat_add(v___x_34_, v___x_35_);
lean_dec(v___x_34_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___redArg___boxed(lean_object* v_w_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Programs_bClass___redArg(v_w_37_);
lean_dec(v_w_37_);
return v_res_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass(lean_object* v_M_39_, lean_object* v_w_40_){
_start:
{
lean_object* v___x_41_; 
v___x_41_ = lp_TensorEngine_TensorEngine_Programs_bClass___redArg(v_w_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_bClass___boxed(lean_object* v_M_42_, lean_object* v_w_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Programs_bClass(v_M_42_, v_w_43_);
lean_dec(v_w_43_);
lean_dec(v_M_42_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(lean_object* v_mat_45_, lean_object* v_tr_46_, lean_object* v_s_47_){
_start:
{
lean_object* v___x_48_; uint8_t v___x_49_; 
lean_inc(v_s_47_);
v___x_48_ = lean_apply_1(v_tr_46_, v_s_47_);
v___x_49_ = lean_unbox(v___x_48_);
if (v___x_49_ == 0)
{
lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_50_ = lean_apply_1(v_mat_45_, v_s_47_);
v___x_51_ = lp_TensorEngine_TensorEngine_Programs_bClass___redArg(v___x_50_);
lean_dec(v___x_50_);
return v___x_51_;
}
else
{
lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_52_ = lean_apply_1(v_mat_45_, v_s_47_);
v___x_53_ = lp_TensorEngine_TensorEngine_Programs_fClass___redArg(v___x_52_);
lean_dec(v___x_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass(lean_object* v_M_54_, lean_object* v_mat_55_, lean_object* v_tr_56_, lean_object* v_s_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(v_mat_55_, v_tr_56_, v_s_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass___boxed(lean_object* v_M_59_, lean_object* v_mat_60_, lean_object* v_tr_61_, lean_object* v_s_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Programs_oppClass(v_M_59_, v_mat_60_, v_tr_61_, v_s_62_);
lean_dec(v_M_59_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_dot___lam__0(lean_object* v_u_64_, lean_object* v_v_65_, lean_object* v_i_66_){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___f_69_; 
lean_inc(v_i_66_);
v___x_67_ = lean_apply_1(v_u_64_, v_i_66_);
v___x_68_ = lean_apply_1(v_v_65_, v_i_66_);
v___f_69_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_69_, 0, v___x_67_);
lean_closure_set(v___f_69_, 1, v___x_68_);
return v___f_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_dot(lean_object* v_n_70_, lean_object* v_u_71_, lean_object* v_v_72_){
_start:
{
lean_object* v___f_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___f_73_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_dot___lam__0), 3, 2);
lean_closure_set(v___f_73_, 0, v_u_71_);
lean_closure_set(v___f_73_, 1, v_v_72_);
v___x_74_ = l_List_finRange(v_n_70_);
v___x_75_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_74_, v___f_73_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___redArg(lean_object* v_k_76_, lean_object* v_A_77_, lean_object* v_s_78_, lean_object* v_i_79_){
_start:
{
uint8_t v___x_80_; 
v___x_80_ = lean_nat_dec_lt(v_s_78_, v_k_76_);
if (v___x_80_ == 0)
{
lean_object* v___x_81_; 
lean_dec(v_i_79_);
lean_dec(v_s_78_);
lean_dec(v_A_77_);
v___x_81_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_81_;
}
else
{
lean_object* v___x_82_; 
v___x_82_ = lean_apply_2(v_A_77_, v_i_79_, v_s_78_);
return v___x_82_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___redArg___boxed(lean_object* v_k_83_, lean_object* v_A_84_, lean_object* v_s_85_, lean_object* v_i_86_){
_start:
{
lean_object* v_res_87_; 
v_res_87_ = lp_TensorEngine_TensorEngine_Programs_colOf___redArg(v_k_83_, v_A_84_, v_s_85_, v_i_86_);
lean_dec(v_k_83_);
return v_res_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf(lean_object* v_n_88_, lean_object* v_k_89_, lean_object* v_A_90_, lean_object* v_s_91_, lean_object* v_i_92_){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_TensorEngine_TensorEngine_Programs_colOf___redArg(v_k_89_, v_A_90_, v_s_91_, v_i_92_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colOf___boxed(lean_object* v_n_94_, lean_object* v_k_95_, lean_object* v_A_96_, lean_object* v_s_97_, lean_object* v_i_98_){
_start:
{
lean_object* v_res_99_; 
v_res_99_ = lp_TensorEngine_TensorEngine_Programs_colOf(v_n_94_, v_k_95_, v_A_96_, v_s_97_, v_i_98_);
lean_dec(v_k_95_);
lean_dec(v_n_94_);
return v_res_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_pg(lean_object* v_k_100_, lean_object* v_00_u03b8_101_, lean_object* v_q_102_, lean_object* v_s_103_, lean_object* v_t_104_){
_start:
{
uint8_t v___x_105_; 
v___x_105_ = lean_nat_dec_lt(v_s_103_, v_k_100_);
if (v___x_105_ == 0)
{
lean_object* v___x_106_; 
lean_dec(v_t_104_);
lean_dec(v_s_103_);
lean_dec(v_q_102_);
lean_dec(v_00_u03b8_101_);
v___x_106_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_106_;
}
else
{
uint8_t v___x_107_; 
v___x_107_ = lean_nat_dec_lt(v_t_104_, v_k_100_);
if (v___x_107_ == 0)
{
lean_object* v___x_108_; 
lean_dec(v_t_104_);
lean_dec(v_s_103_);
lean_dec(v_q_102_);
lean_dec(v_00_u03b8_101_);
v___x_108_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_108_;
}
else
{
lean_object* v___x_109_; 
v___x_109_ = lean_apply_3(v_00_u03b8_101_, v_s_103_, v_t_104_, v_q_102_);
return v___x_109_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_pg___boxed(lean_object* v_k_110_, lean_object* v_00_u03b8_111_, lean_object* v_q_112_, lean_object* v_s_113_, lean_object* v_t_114_){
_start:
{
lean_object* v_res_115_; 
v_res_115_ = lp_TensorEngine_TensorEngine_Programs_pg(v_k_110_, v_00_u03b8_111_, v_q_112_, v_s_113_, v_t_114_);
lean_dec(v_k_110_);
return v_res_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_sg(lean_object* v_k_116_, lean_object* v_S_117_, lean_object* v_q_118_, lean_object* v_s_119_){
_start:
{
uint8_t v___x_120_; 
v___x_120_ = lean_nat_dec_lt(v_s_119_, v_k_116_);
if (v___x_120_ == 0)
{
lean_object* v___x_121_; 
lean_dec(v_s_119_);
lean_dec(v_q_118_);
lean_dec(v_S_117_);
v___x_121_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_121_;
}
else
{
lean_object* v___x_122_; 
v___x_122_ = lean_apply_2(v_S_117_, v_s_119_, v_q_118_);
return v___x_122_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_sg___boxed(lean_object* v_k_123_, lean_object* v_S_124_, lean_object* v_q_125_, lean_object* v_s_126_){
_start:
{
lean_object* v_res_127_; 
v_res_127_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_123_, v_S_124_, v_q_125_, v_s_126_);
lean_dec(v_k_123_);
return v_res_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object* v_k_128_, lean_object* v_e_129_, lean_object* v_s_130_){
_start:
{
uint8_t v___x_131_; 
v___x_131_ = lean_nat_dec_lt(v_s_130_, v_k_128_);
if (v___x_131_ == 0)
{
lean_object* v___x_132_; 
lean_dec(v_s_130_);
lean_dec(v_e_129_);
v___x_132_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_132_;
}
else
{
lean_object* v___x_133_; 
v___x_133_ = lean_apply_1(v_e_129_, v_s_130_);
return v___x_133_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object* v_k_134_, lean_object* v_e_135_, lean_object* v_s_136_){
_start:
{
lean_object* v_res_137_; 
v_res_137_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_134_, v_e_135_, v_s_136_);
lean_dec(v_k_134_);
return v_res_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__0(lean_object* v_x_138_){
_start:
{
lean_object* v___x_139_; 
v___x_139_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__0___boxed(lean_object* v_x_140_){
_start:
{
lean_object* v_res_141_; 
v_res_141_ = lp_TensorEngine_TensorEngine_Programs_growP___lam__0(v_x_140_);
lean_dec(v_x_140_);
return v_res_141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__1(lean_object* v_00_u03b8_142_, lean_object* v_k_143_, lean_object* v___f_144_, lean_object* v_s_145_, lean_object* v___y_146_, lean_object* v___y_147_){
_start:
{
lean_object* v___x_148_; lean_object* v___x_33__overap_149_; lean_object* v___x_150_; 
v___x_148_ = lean_apply_1(v_00_u03b8_142_, v_s_145_);
v___x_33__overap_149_ = lp_mathlib_Fin_snoc___redArg(v_k_143_, v___x_148_, v___f_144_, v___y_146_);
v___x_150_ = lean_apply_1(v___x_33__overap_149_, v___y_147_);
return v___x_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___lam__1___boxed(lean_object* v_00_u03b8_151_, lean_object* v_k_152_, lean_object* v___f_153_, lean_object* v_s_154_, lean_object* v___y_155_, lean_object* v___y_156_){
_start:
{
lean_object* v_res_157_; 
v_res_157_ = lp_TensorEngine_TensorEngine_Programs_growP___lam__1(v_00_u03b8_151_, v_k_152_, v___f_153_, v_s_154_, v___y_155_, v___y_156_);
lean_dec(v___f_153_);
lean_dec(v_k_152_);
return v_res_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP(lean_object* v_k_159_, lean_object* v_00_u03b8_160_, lean_object* v_r_161_, lean_object* v_i_162_, lean_object* v_a_163_, lean_object* v_a_164_){
_start:
{
lean_object* v___f_165_; lean_object* v___f_166_; lean_object* v___x_11__overap_167_; lean_object* v___x_168_; 
v___f_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_growP___closed__0));
lean_inc(v_k_159_);
v___f_166_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_growP___lam__1___boxed), 6, 3);
lean_closure_set(v___f_166_, 0, v_00_u03b8_160_);
lean_closure_set(v___f_166_, 1, v_k_159_);
lean_closure_set(v___f_166_, 2, v___f_165_);
v___x_11__overap_167_ = lp_mathlib_Fin_snoc___redArg(v_k_159_, v___f_166_, v_r_161_, v_i_162_);
lean_dec(v_k_159_);
v___x_168_ = lean_apply_2(v___x_11__overap_167_, v_a_163_, v_a_164_);
return v___x_168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_growP___boxed(lean_object* v_k_169_, lean_object* v_00_u03b8_170_, lean_object* v_r_171_, lean_object* v_i_172_, lean_object* v_a_173_, lean_object* v_a_174_){
_start:
{
lean_object* v_res_175_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Programs_growP(v_k_169_, v_00_u03b8_170_, v_r_171_, v_i_172_, v_a_173_, v_a_174_);
lean_dec(v_r_171_);
return v_res_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP___redArg(lean_object* v_00_u03b8_176_, lean_object* v_s_177_, lean_object* v_t_178_, lean_object* v_a_179_){
_start:
{
lean_object* v___x_180_; 
v___x_180_ = lean_apply_3(v_00_u03b8_176_, v_s_177_, v_t_178_, v_a_179_);
return v___x_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP(lean_object* v_k_181_, lean_object* v_00_u03b8_182_, lean_object* v_s_183_, lean_object* v_t_184_, lean_object* v_a_185_){
_start:
{
lean_object* v___x_186_; 
v___x_186_ = lean_apply_3(v_00_u03b8_182_, v_s_183_, v_t_184_, v_a_185_);
return v___x_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restP___boxed(lean_object* v_k_187_, lean_object* v_00_u03b8_188_, lean_object* v_s_189_, lean_object* v_t_190_, lean_object* v_a_191_){
_start:
{
lean_object* v_res_192_; 
v_res_192_ = lp_TensorEngine_TensorEngine_Programs_restP(v_k_187_, v_00_u03b8_188_, v_s_189_, v_t_190_, v_a_191_);
lean_dec(v_k_187_);
return v_res_192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_193_ = lean_unsigned_to_nat(4u);
v___x_194_ = lean_unsigned_to_nat(1u);
v___x_195_ = lean_nat_mod(v___x_194_, v___x_193_);
return v___x_195_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1(void){
_start:
{
lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; 
v___x_196_ = lean_unsigned_to_nat(2u);
v___x_197_ = lean_unsigned_to_nat(1u);
v___x_198_ = lean_nat_mod(v___x_197_, v___x_196_);
return v___x_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0(lean_object* v_mat_199_, lean_object* v_tr_200_, lean_object* v_s_201_, lean_object* v_m_202_, lean_object* v_00_u03b8_203_, lean_object* v_k_204_, lean_object* v_S_205_, lean_object* v_t_206_){
_start:
{
lean_object* v___x_207_; lean_object* v___x_208_; uint8_t v___x_209_; 
lean_inc(v_t_206_);
lean_inc_ref(v_tr_200_);
lean_inc_ref(v_mat_199_);
v___x_207_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_199_, v_tr_200_, v_t_206_);
lean_inc(v_s_201_);
v___x_208_ = lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(v_mat_199_, v_tr_200_, v_s_201_);
v___x_209_ = lean_nat_dec_eq(v___x_207_, v___x_208_);
lean_dec(v___x_208_);
lean_dec(v___x_207_);
if (v___x_209_ == 0)
{
lean_object* v___x_210_; 
lean_dec(v_t_206_);
lean_dec(v_S_205_);
lean_dec(v_00_u03b8_203_);
lean_dec(v_s_201_);
v___x_210_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_210_;
}
else
{
lean_object* v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___f_215_; 
v___x_211_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__0);
lean_inc(v_t_206_);
v___x_212_ = lp_TensorEngine_TensorEngine_Programs_pg(v_m_202_, v_00_u03b8_203_, v___x_211_, v_s_201_, v_t_206_);
v___x_213_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1, &lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1);
v___x_214_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_204_, v_S_205_, v___x_213_, v_t_206_);
v___f_215_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_215_, 0, v___x_212_);
lean_closure_set(v___f_215_, 1, v___x_214_);
return v___f_215_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___boxed(lean_object* v_mat_216_, lean_object* v_tr_217_, lean_object* v_s_218_, lean_object* v_m_219_, lean_object* v_00_u03b8_220_, lean_object* v_k_221_, lean_object* v_S_222_, lean_object* v_t_223_){
_start:
{
lean_object* v_res_224_; 
v_res_224_ = lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0(v_mat_216_, v_tr_217_, v_s_218_, v_m_219_, v_00_u03b8_220_, v_k_221_, v_S_222_, v_t_223_);
lean_dec(v_k_221_);
lean_dec(v_m_219_);
return v_res_224_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___redArg(lean_object* v_mat_225_, lean_object* v_tr_226_, lean_object* v_k_227_, lean_object* v_m_228_, lean_object* v_00_u03b8_229_, lean_object* v_S_230_, lean_object* v_e_231_, lean_object* v_s_232_){
_start:
{
lean_object* v___f_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___f_237_; lean_object* v___f_238_; 
lean_inc_n(v_s_232_, 2);
v___f_233_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___boxed), 8, 7);
lean_closure_set(v___f_233_, 0, v_mat_225_);
lean_closure_set(v___f_233_, 1, v_tr_226_);
lean_closure_set(v___f_233_, 2, v_s_232_);
lean_closure_set(v___f_233_, 3, v_m_228_);
lean_closure_set(v___f_233_, 4, v_00_u03b8_229_);
lean_closure_set(v___f_233_, 5, v_k_227_);
lean_closure_set(v___f_233_, 6, v_S_230_);
v___x_234_ = lean_apply_1(v_e_231_, v_s_232_);
v___x_235_ = l_List_finRange(v_s_232_);
v___x_236_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_235_, v___f_233_);
v___f_237_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_237_, 0, v___x_236_);
v___f_238_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_238_, 0, v___x_234_);
lean_closure_set(v___f_238_, 1, v___f_237_);
return v___f_238_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow(lean_object* v_M_239_, lean_object* v_mat_240_, lean_object* v_tr_241_, lean_object* v_k_242_, lean_object* v_m_243_, lean_object* v_00_u03b8_244_, lean_object* v_S_245_, lean_object* v_e_246_, lean_object* v_s_247_){
_start:
{
lean_object* v___x_248_; 
v___x_248_ = lp_TensorEngine_TensorEngine_Programs_aRow___redArg(v_mat_240_, v_tr_241_, v_k_242_, v_m_243_, v_00_u03b8_244_, v_S_245_, v_e_246_, v_s_247_);
return v___x_248_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_aRow___boxed(lean_object* v_M_249_, lean_object* v_mat_250_, lean_object* v_tr_251_, lean_object* v_k_252_, lean_object* v_m_253_, lean_object* v_00_u03b8_254_, lean_object* v_S_255_, lean_object* v_e_256_, lean_object* v_s_257_){
_start:
{
lean_object* v_res_258_; 
v_res_258_ = lp_TensorEngine_TensorEngine_Programs_aRow(v_M_249_, v_mat_250_, v_tr_251_, v_k_252_, v_m_253_, v_00_u03b8_254_, v_S_255_, v_e_256_, v_s_257_);
lean_dec(v_M_249_);
return v_res_258_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0(lean_object* v_mat_259_, lean_object* v_tr_260_, lean_object* v_s_261_, lean_object* v___x_262_, lean_object* v_m_263_, lean_object* v_00_u03b8_264_, lean_object* v_k_265_, lean_object* v_S_266_, lean_object* v_t_267_){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; uint8_t v___x_270_; 
lean_inc(v_t_267_);
lean_inc_ref(v_tr_260_);
lean_inc_ref(v_mat_259_);
v___x_268_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_259_, v_tr_260_, v_t_267_);
lean_inc(v_s_261_);
v___x_269_ = lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(v_mat_259_, v_tr_260_, v_s_261_);
v___x_270_ = lean_nat_dec_eq(v___x_268_, v___x_269_);
lean_dec(v___x_269_);
lean_dec(v___x_268_);
if (v___x_270_ == 0)
{
lean_object* v___x_271_; 
lean_dec(v_t_267_);
lean_dec(v_S_266_);
lean_dec(v_00_u03b8_264_);
lean_dec(v_s_261_);
v___x_271_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_271_;
}
else
{
lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___f_277_; 
v___x_272_ = lean_unsigned_to_nat(2u);
v___x_273_ = lean_nat_mod(v___x_272_, v___x_262_);
lean_inc(v_t_267_);
v___x_274_ = lp_TensorEngine_TensorEngine_Programs_pg(v_m_263_, v_00_u03b8_264_, v___x_273_, v_s_261_, v_t_267_);
v___x_275_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1, &lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_aRow___redArg___lam__0___closed__1);
v___x_276_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_265_, v_S_266_, v___x_275_, v_t_267_);
v___f_277_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_277_, 0, v___x_274_);
lean_closure_set(v___f_277_, 1, v___x_276_);
return v___f_277_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0___boxed(lean_object* v_mat_278_, lean_object* v_tr_279_, lean_object* v_s_280_, lean_object* v___x_281_, lean_object* v_m_282_, lean_object* v_00_u03b8_283_, lean_object* v_k_284_, lean_object* v_S_285_, lean_object* v_t_286_){
_start:
{
lean_object* v_res_287_; 
v_res_287_ = lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0(v_mat_278_, v_tr_279_, v_s_280_, v___x_281_, v_m_282_, v_00_u03b8_283_, v_k_284_, v_S_285_, v_t_286_);
lean_dec(v_k_284_);
lean_dec(v_m_282_);
lean_dec(v___x_281_);
return v_res_287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0(void){
_start:
{
lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_288_ = lean_unsigned_to_nat(4u);
v___x_289_ = lean_unsigned_to_nat(3u);
v___x_290_ = lean_nat_mod(v___x_289_, v___x_288_);
return v___x_290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1(void){
_start:
{
lean_object* v___x_291_; lean_object* v___x_292_; lean_object* v___x_293_; 
v___x_291_ = lean_unsigned_to_nat(4u);
v___x_292_ = lean_unsigned_to_nat(0u);
v___x_293_ = lean_nat_mod(v___x_292_, v___x_291_);
return v___x_293_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___redArg(lean_object* v_mat_294_, lean_object* v_tr_295_, lean_object* v_k_296_, lean_object* v_m_297_, lean_object* v_00_u03b8_298_, lean_object* v_S_299_, lean_object* v_e_300_, lean_object* v_s_301_){
_start:
{
lean_object* v___x_302_; lean_object* v___f_303_; lean_object* v___x_304_; lean_object* v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; lean_object* v___f_309_; lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___f_312_; lean_object* v___f_313_; 
v___x_302_ = lean_unsigned_to_nat(4u);
lean_inc(v_S_299_);
lean_inc(v_k_296_);
lean_inc_n(v_00_u03b8_298_, 3);
lean_inc(v_m_297_);
lean_inc_n(v_s_301_, 6);
lean_inc_ref(v_tr_295_);
lean_inc_ref(v_mat_294_);
v___f_303_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___lam__0___boxed), 9, 8);
lean_closure_set(v___f_303_, 0, v_mat_294_);
lean_closure_set(v___f_303_, 1, v_tr_295_);
lean_closure_set(v___f_303_, 2, v_s_301_);
lean_closure_set(v___f_303_, 3, v___x_302_);
lean_closure_set(v___f_303_, 4, v_m_297_);
lean_closure_set(v___f_303_, 5, v_00_u03b8_298_);
lean_closure_set(v___f_303_, 6, v_k_296_);
lean_closure_set(v___f_303_, 7, v_S_299_);
v___x_304_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0);
v___x_305_ = lp_TensorEngine_TensorEngine_Programs_pg(v_m_297_, v_00_u03b8_298_, v___x_304_, v_s_301_, v_s_301_);
v___x_306_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1);
v___x_307_ = lp_TensorEngine_TensorEngine_Programs_pg(v_m_297_, v_00_u03b8_298_, v___x_306_, v_s_301_, v_s_301_);
v___x_308_ = lp_TensorEngine_TensorEngine_Programs_aRow___redArg(v_mat_294_, v_tr_295_, v_k_296_, v_m_297_, v_00_u03b8_298_, v_S_299_, v_e_300_, v_s_301_);
v___f_309_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_309_, 0, v___x_307_);
lean_closure_set(v___f_309_, 1, v___x_308_);
v___x_310_ = l_List_finRange(v_s_301_);
v___x_311_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_310_, v___f_303_);
v___f_312_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_312_, 0, v___f_309_);
lean_closure_set(v___f_312_, 1, v___x_311_);
v___f_313_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_313_, 0, v___x_305_);
lean_closure_set(v___f_313_, 1, v___f_312_);
return v___f_313_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow(lean_object* v_M_314_, lean_object* v_mat_315_, lean_object* v_tr_316_, lean_object* v_k_317_, lean_object* v_m_318_, lean_object* v_00_u03b8_319_, lean_object* v_S_320_, lean_object* v_e_321_, lean_object* v_s_322_){
_start:
{
lean_object* v___x_323_; 
v___x_323_ = lp_TensorEngine_TensorEngine_Programs_gamRow___redArg(v_mat_315_, v_tr_316_, v_k_317_, v_m_318_, v_00_u03b8_319_, v_S_320_, v_e_321_, v_s_322_);
return v___x_323_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_gamRow___boxed(lean_object* v_M_324_, lean_object* v_mat_325_, lean_object* v_tr_326_, lean_object* v_k_327_, lean_object* v_m_328_, lean_object* v_00_u03b8_329_, lean_object* v_S_330_, lean_object* v_e_331_, lean_object* v_s_332_){
_start:
{
lean_object* v_res_333_; 
v_res_333_ = lp_TensorEngine_TensorEngine_Programs_gamRow(v_M_324_, v_mat_325_, v_tr_326_, v_k_327_, v_m_328_, v_00_u03b8_329_, v_S_330_, v_e_331_, v_s_332_);
lean_dec(v_M_324_);
return v_res_333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__0(lean_object* v_mat_334_, lean_object* v_tr_335_, lean_object* v_k_336_, lean_object* v_00_u03b8_337_, lean_object* v_S_338_, lean_object* v_e_339_, lean_object* v_s_340_){
_start:
{
lean_object* v___x_341_; lean_object* v___x_342_; uint8_t v___x_343_; 
lean_inc(v_s_340_);
lean_inc_ref_n(v_tr_335_, 2);
lean_inc_ref_n(v_mat_334_, 2);
v___x_341_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_334_, v_tr_335_, v_s_340_);
lean_inc(v_k_336_);
v___x_342_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_334_, v_tr_335_, v_k_336_);
v___x_343_ = lean_nat_dec_eq(v___x_341_, v___x_342_);
lean_dec(v___x_342_);
lean_dec(v___x_341_);
if (v___x_343_ == 0)
{
lean_object* v___x_344_; 
lean_dec(v_s_340_);
lean_dec(v_e_339_);
lean_dec(v_S_338_);
lean_dec(v_00_u03b8_337_);
lean_dec(v_k_336_);
lean_dec_ref(v_tr_335_);
lean_dec_ref(v_mat_334_);
v___x_344_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_344_;
}
else
{
lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___f_350_; 
v___x_345_ = lean_unsigned_to_nat(1u);
v___x_346_ = lean_nat_add(v_k_336_, v___x_345_);
v___x_347_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1);
lean_inc(v_s_340_);
lean_inc(v_k_336_);
lean_inc(v_00_u03b8_337_);
v___x_348_ = lp_TensorEngine_TensorEngine_Programs_pg(v___x_346_, v_00_u03b8_337_, v___x_347_, v_k_336_, v_s_340_);
v___x_349_ = lp_TensorEngine_TensorEngine_Programs_gamRow___redArg(v_mat_334_, v_tr_335_, v_k_336_, v___x_346_, v_00_u03b8_337_, v_S_338_, v_e_339_, v_s_340_);
v___f_350_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_350_, 0, v___x_348_);
lean_closure_set(v___f_350_, 1, v___x_349_);
return v___f_350_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1(lean_object* v_mat_351_, lean_object* v_tr_352_, lean_object* v_k_353_, lean_object* v___x_354_, lean_object* v___x_355_, lean_object* v_00_u03b8_356_, lean_object* v___x_357_, lean_object* v_S_358_, lean_object* v_t_359_){
_start:
{
lean_object* v___x_360_; lean_object* v___x_361_; uint8_t v___x_362_; 
lean_inc(v_t_359_);
lean_inc_ref(v_tr_352_);
lean_inc_ref(v_mat_351_);
v___x_360_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_351_, v_tr_352_, v_t_359_);
lean_inc(v_k_353_);
v___x_361_ = lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(v_mat_351_, v_tr_352_, v_k_353_);
v___x_362_ = lean_nat_dec_eq(v___x_360_, v___x_361_);
lean_dec(v___x_361_);
lean_dec(v___x_360_);
if (v___x_362_ == 0)
{
lean_object* v___x_363_; 
lean_dec(v_t_359_);
lean_dec(v_S_358_);
lean_dec(v_00_u03b8_356_);
lean_dec(v_k_353_);
v___x_363_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_363_;
}
else
{
lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___f_369_; 
v___x_364_ = lean_unsigned_to_nat(2u);
v___x_365_ = lean_nat_mod(v___x_364_, v___x_354_);
lean_inc(v_t_359_);
lean_inc(v_k_353_);
v___x_366_ = lp_TensorEngine_TensorEngine_Programs_pg(v___x_355_, v_00_u03b8_356_, v___x_365_, v_k_353_, v_t_359_);
v___x_367_ = lean_nat_mod(v___x_357_, v___x_364_);
v___x_368_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_353_, v_S_358_, v___x_367_, v_t_359_);
lean_dec(v_k_353_);
v___f_369_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_369_, 0, v___x_366_);
lean_closure_set(v___f_369_, 1, v___x_368_);
return v___f_369_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1___boxed(lean_object* v_mat_370_, lean_object* v_tr_371_, lean_object* v_k_372_, lean_object* v___x_373_, lean_object* v___x_374_, lean_object* v_00_u03b8_375_, lean_object* v___x_376_, lean_object* v_S_377_, lean_object* v_t_378_){
_start:
{
lean_object* v_res_379_; 
v_res_379_ = lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1(v_mat_370_, v_tr_371_, v_k_372_, v___x_373_, v___x_374_, v_00_u03b8_375_, v___x_376_, v_S_377_, v_t_378_);
lean_dec(v___x_376_);
lean_dec(v___x_374_);
lean_dec(v___x_373_);
return v_res_379_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___redArg(lean_object* v_mat_380_, lean_object* v_tr_381_, lean_object* v_k_382_, lean_object* v_00_u03b8_383_, lean_object* v_S_384_, lean_object* v_e_385_){
_start:
{
lean_object* v___f_386_; lean_object* v___x_387_; lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___f_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___f_396_; lean_object* v___f_397_; lean_object* v___x_398_; lean_object* v___f_399_; 
lean_inc(v_e_385_);
lean_inc_n(v_S_384_, 2);
lean_inc_n(v_00_u03b8_383_, 3);
lean_inc_n(v_k_382_, 6);
lean_inc_ref_n(v_tr_381_, 2);
lean_inc_ref_n(v_mat_380_, 2);
v___f_386_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__0), 7, 6);
lean_closure_set(v___f_386_, 0, v_mat_380_);
lean_closure_set(v___f_386_, 1, v_tr_381_);
lean_closure_set(v___f_386_, 2, v_k_382_);
lean_closure_set(v___f_386_, 3, v_00_u03b8_383_);
lean_closure_set(v___f_386_, 4, v_S_384_);
lean_closure_set(v___f_386_, 5, v_e_385_);
v___x_387_ = l_List_finRange(v_k_382_);
lean_inc(v___x_387_);
v___x_388_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_387_, v___f_386_);
v___x_389_ = lean_unsigned_to_nat(1u);
v___x_390_ = lean_nat_add(v_k_382_, v___x_389_);
v___x_391_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_390_);
v___f_392_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_newG___redArg___lam__1___boxed), 9, 8);
lean_closure_set(v___f_392_, 0, v_mat_380_);
lean_closure_set(v___f_392_, 1, v_tr_381_);
lean_closure_set(v___f_392_, 2, v_k_382_);
lean_closure_set(v___f_392_, 3, v___x_391_);
lean_closure_set(v___f_392_, 4, v___x_390_);
lean_closure_set(v___f_392_, 5, v_00_u03b8_383_);
lean_closure_set(v___f_392_, 6, v___x_389_);
lean_closure_set(v___f_392_, 7, v_S_384_);
v___x_393_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__1);
v___x_394_ = lp_TensorEngine_TensorEngine_Programs_pg(v___x_390_, v_00_u03b8_383_, v___x_393_, v_k_382_, v_k_382_);
v___x_395_ = lp_TensorEngine_TensorEngine_Programs_aRow___redArg(v_mat_380_, v_tr_381_, v_k_382_, v___x_390_, v_00_u03b8_383_, v_S_384_, v_e_385_, v_k_382_);
v___f_396_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_396_, 0, v___x_394_);
lean_closure_set(v___f_396_, 1, v___x_395_);
v___f_397_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_397_, 0, v___x_388_);
lean_closure_set(v___f_397_, 1, v___f_396_);
v___x_398_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_387_, v___f_392_);
v___f_399_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_399_, 0, v___f_397_);
lean_closure_set(v___f_399_, 1, v___x_398_);
return v___f_399_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG(lean_object* v_M_400_, lean_object* v_mat_401_, lean_object* v_tr_402_, lean_object* v_k_403_, lean_object* v_00_u03b8_404_, lean_object* v_S_405_, lean_object* v_e_406_){
_start:
{
lean_object* v___x_407_; 
v___x_407_ = lp_TensorEngine_TensorEngine_Programs_newG___redArg(v_mat_401_, v_tr_402_, v_k_403_, v_00_u03b8_404_, v_S_405_, v_e_406_);
return v___x_407_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newG___boxed(lean_object* v_M_408_, lean_object* v_mat_409_, lean_object* v_tr_410_, lean_object* v_k_411_, lean_object* v_00_u03b8_412_, lean_object* v_S_413_, lean_object* v_e_414_){
_start:
{
lean_object* v_res_415_; 
v_res_415_ = lp_TensorEngine_TensorEngine_Programs_newG(v_M_408_, v_mat_409_, v_tr_410_, v_k_411_, v_00_u03b8_412_, v_S_413_, v_e_414_);
lean_dec(v_M_408_);
return v_res_415_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; 
v___x_416_ = lean_unsigned_to_nat(2u);
v___x_417_ = lean_unsigned_to_nat(0u);
v___x_418_ = lean_nat_mod(v___x_417_, v___x_416_);
return v___x_418_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0(lean_object* v_S_419_, lean_object* v_s_420_){
_start:
{
lean_object* v___x_421_; lean_object* v___x_422_; 
v___x_421_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0);
v___x_422_ = lean_apply_2(v_S_419_, v_s_420_, v___x_421_);
return v___x_422_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1(lean_object* v_mat_423_, lean_object* v_tr_424_, lean_object* v_k_425_, lean_object* v___x_426_, lean_object* v___x_427_, lean_object* v_00_u03b8_428_, lean_object* v___x_429_, lean_object* v_S_430_, lean_object* v_u_431_){
_start:
{
lean_object* v___x_432_; lean_object* v___x_433_; uint8_t v___x_434_; 
lean_inc(v_u_431_);
lean_inc_ref(v_tr_424_);
lean_inc_ref(v_mat_423_);
v___x_432_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_423_, v_tr_424_, v_u_431_);
lean_inc(v_k_425_);
v___x_433_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_423_, v_tr_424_, v_k_425_);
v___x_434_ = lean_nat_dec_eq(v___x_432_, v___x_433_);
lean_dec(v___x_433_);
lean_dec(v___x_432_);
if (v___x_434_ == 0)
{
lean_object* v___x_435_; 
lean_dec(v_u_431_);
lean_dec(v_S_430_);
lean_dec(v_00_u03b8_428_);
lean_dec(v_k_425_);
v___x_435_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_435_;
}
else
{
lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___f_442_; 
v___x_436_ = lean_unsigned_to_nat(2u);
v___x_437_ = lean_unsigned_to_nat(0u);
v___x_438_ = lean_nat_mod(v___x_437_, v___x_426_);
lean_inc(v_u_431_);
lean_inc(v_k_425_);
v___x_439_ = lp_TensorEngine_TensorEngine_Programs_pg(v___x_427_, v_00_u03b8_428_, v___x_438_, v_k_425_, v_u_431_);
v___x_440_ = lean_nat_mod(v___x_429_, v___x_436_);
v___x_441_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_425_, v_S_430_, v___x_440_, v_u_431_);
lean_dec(v_k_425_);
v___f_442_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_442_, 0, v___x_439_);
lean_closure_set(v___f_442_, 1, v___x_441_);
return v___f_442_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1___boxed(lean_object* v_mat_443_, lean_object* v_tr_444_, lean_object* v_k_445_, lean_object* v___x_446_, lean_object* v___x_447_, lean_object* v_00_u03b8_448_, lean_object* v___x_449_, lean_object* v_S_450_, lean_object* v_u_451_){
_start:
{
lean_object* v_res_452_; 
v_res_452_ = lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1(v_mat_443_, v_tr_444_, v_k_445_, v___x_446_, v___x_447_, v_00_u03b8_448_, v___x_449_, v_S_450_, v_u_451_);
lean_dec(v___x_449_);
lean_dec(v___x_447_);
lean_dec(v___x_446_);
return v_res_452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___redArg(lean_object* v_mat_453_, lean_object* v_tr_454_, lean_object* v_00_u03c3_455_, lean_object* v_00_u03c6_456_, lean_object* v_k_457_, lean_object* v_00_u03b8_458_, lean_object* v_S_459_){
_start:
{
lean_object* v___f_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___f_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___f_470_; lean_object* v___f_471_; lean_object* v___f_472_; 
lean_inc(v_S_459_);
v___f_460_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0), 2, 1);
lean_closure_set(v___f_460_, 0, v_S_459_);
v___x_461_ = lean_unsigned_to_nat(1u);
v___x_462_ = lean_nat_add(v_k_457_, v___x_461_);
v___x_463_ = lean_unsigned_to_nat(4u);
lean_inc(v_00_u03b8_458_);
lean_inc(v___x_462_);
lean_inc_n(v_k_457_, 4);
v___f_464_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__1___boxed), 9, 8);
lean_closure_set(v___f_464_, 0, v_mat_453_);
lean_closure_set(v___f_464_, 1, v_tr_454_);
lean_closure_set(v___f_464_, 2, v_k_457_);
lean_closure_set(v___f_464_, 3, v___x_463_);
lean_closure_set(v___f_464_, 4, v___x_462_);
lean_closure_set(v___f_464_, 5, v_00_u03b8_458_);
lean_closure_set(v___f_464_, 6, v___x_461_);
lean_closure_set(v___f_464_, 7, v_S_459_);
v___x_465_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_gamRow___redArg___closed__0);
v___x_466_ = lp_TensorEngine_TensorEngine_Programs_pg(v___x_462_, v_00_u03b8_458_, v___x_465_, v_k_457_, v_k_457_);
lean_dec(v___x_462_);
v___x_467_ = lp_TensorEngine_TensorEngine_Programs_inp(v_00_u03c3_455_, v_00_u03c6_456_, v_k_457_, v_k_457_, v___f_460_);
v___x_468_ = l_List_finRange(v_k_457_);
v___x_469_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_468_, v___f_464_);
v___f_470_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_470_, 0, v___x_469_);
v___f_471_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_471_, 0, v___x_467_);
lean_closure_set(v___f_471_, 1, v___f_470_);
v___f_472_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_472_, 0, v___x_466_);
lean_closure_set(v___f_472_, 1, v___f_471_);
return v___f_472_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD(lean_object* v_M_473_, lean_object* v_mat_474_, lean_object* v_tr_475_, lean_object* v_00_u03c3_476_, lean_object* v_00_u03c6_477_, lean_object* v_k_478_, lean_object* v_00_u03b8_479_, lean_object* v_S_480_){
_start:
{
lean_object* v___x_481_; 
v___x_481_ = lp_TensorEngine_TensorEngine_Programs_newD___redArg(v_mat_474_, v_tr_475_, v_00_u03c3_476_, v_00_u03c6_477_, v_k_478_, v_00_u03b8_479_, v_S_480_);
return v___x_481_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_newD___boxed(lean_object* v_M_482_, lean_object* v_mat_483_, lean_object* v_tr_484_, lean_object* v_00_u03c3_485_, lean_object* v_00_u03c6_486_, lean_object* v_k_487_, lean_object* v_00_u03b8_488_, lean_object* v_S_489_){
_start:
{
lean_object* v_res_490_; 
v_res_490_ = lp_TensorEngine_TensorEngine_Programs_newD(v_M_482_, v_mat_483_, v_tr_484_, v_00_u03c3_485_, v_00_u03c6_486_, v_k_487_, v_00_u03b8_488_, v_S_489_);
lean_dec(v_M_482_);
return v_res_490_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0(lean_object* v___y_491_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0___boxed(lean_object* v___y_492_){
_start:
{
lean_object* v_res_493_; 
v_res_493_ = lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__0(v___y_492_);
lean_dec(v___y_492_);
return v_res_493_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1(lean_object* v___x_494_, lean_object* v___f_495_, lean_object* v___y_496_){
_start:
{
lean_object* v___x_497_; 
v___x_497_ = l_Fin_cases___redArg(v___x_494_, v___f_495_, v___y_496_);
return v___x_497_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1___boxed(lean_object* v___x_498_, lean_object* v___f_499_, lean_object* v___y_500_){
_start:
{
lean_object* v_res_501_; 
v_res_501_ = lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1(v___x_498_, v___f_499_, v___y_500_);
lean_dec(v___y_500_);
lean_dec(v___x_498_);
return v_res_501_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg___boxed(lean_object* v_mat_503_, lean_object* v_tr_504_, lean_object* v_00_u03c3_505_, lean_object* v_00_u03c6_506_, lean_object* v_x_507_, lean_object* v_a_508_, lean_object* v_a_509_, lean_object* v_a_510_, lean_object* v_a_511_){
_start:
{
lean_object* v_res_512_; 
v_res_512_ = lp_TensorEngine_TensorEngine_Programs_stG___redArg(v_mat_503_, v_tr_504_, v_00_u03c3_505_, v_00_u03c6_506_, v_x_507_, v_a_508_, v_a_509_, v_a_510_, v_a_511_);
lean_dec(v_x_507_);
return v_res_512_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___redArg(lean_object* v_mat_513_, lean_object* v_tr_514_, lean_object* v_00_u03c3_515_, lean_object* v_00_u03c6_516_, lean_object* v_x_517_, lean_object* v_a_518_, lean_object* v_a_519_, lean_object* v_a_520_, lean_object* v_a_521_){
_start:
{
lean_object* v_zero_522_; uint8_t v_isZero_523_; lean_object* v___f_524_; lean_object* v_one_525_; lean_object* v_n_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___f_534_; lean_object* v___f_535_; lean_object* v___x_145__overap_536_; lean_object* v___x_537_; 
v_zero_522_ = lean_unsigned_to_nat(0u);
v_isZero_523_ = lean_nat_dec_eq(v_x_517_, v_zero_522_);
v___f_524_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_stG___redArg___closed__0));
v_one_525_ = lean_unsigned_to_nat(1u);
v_n_526_ = lean_nat_sub(v_x_517_, v_one_525_);
lean_inc_n(v_a_518_, 2);
lean_inc_n(v_n_526_, 5);
v___x_527_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restP___boxed), 5, 2);
lean_closure_set(v___x_527_, 0, v_n_526_);
lean_closure_set(v___x_527_, 1, v_a_518_);
lean_inc(v_a_519_);
v___x_528_ = lean_alloc_closure((void*)(lp_mathlib_Fin_init___boxed), 4, 3);
lean_closure_set(v___x_528_, 0, v_n_526_);
lean_closure_set(v___x_528_, 1, lean_box(0));
lean_closure_set(v___x_528_, 2, v_a_519_);
lean_inc(v_00_u03c6_516_);
lean_inc(v_00_u03c3_515_);
lean_inc_ref_n(v_tr_514_, 2);
lean_inc_ref_n(v_mat_513_, 2);
v___x_529_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_stG___redArg___boxed), 9, 7);
lean_closure_set(v___x_529_, 0, v_mat_513_);
lean_closure_set(v___x_529_, 1, v_tr_514_);
lean_closure_set(v___x_529_, 2, v_00_u03c3_515_);
lean_closure_set(v___x_529_, 3, v_00_u03c6_516_);
lean_closure_set(v___x_529_, 4, v_n_526_);
lean_closure_set(v___x_529_, 5, v___x_527_);
lean_closure_set(v___x_529_, 6, v___x_528_);
v___x_530_ = lean_nat_add(v_n_526_, v_one_525_);
v___x_531_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_531_, 0, v___x_530_);
lean_closure_set(v___x_531_, 1, v_a_519_);
lean_inc_ref_n(v___x_529_, 2);
v___x_532_ = lp_TensorEngine_TensorEngine_Programs_newG___redArg(v_mat_513_, v_tr_514_, v_n_526_, v_a_518_, v___x_529_, v___x_531_);
v___x_533_ = lp_TensorEngine_TensorEngine_Programs_newD___redArg(v_mat_513_, v_tr_514_, v_00_u03c3_515_, v_00_u03c6_516_, v_n_526_, v_a_518_, v___x_529_);
v___f_534_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_534_, 0, v___x_533_);
lean_closure_set(v___f_534_, 1, v___f_524_);
v___f_535_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_stG___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_535_, 0, v___x_532_);
lean_closure_set(v___f_535_, 1, v___f_534_);
v___x_145__overap_536_ = lp_mathlib_Fin_snoc___redArg(v_n_526_, v___x_529_, v___f_535_, v_a_520_);
lean_dec_ref(v___f_535_);
lean_dec(v_n_526_);
v___x_537_ = lean_apply_1(v___x_145__overap_536_, v_a_521_);
return v___x_537_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG(lean_object* v_M_538_, lean_object* v_mat_539_, lean_object* v_tr_540_, lean_object* v_00_u03c3_541_, lean_object* v_00_u03c6_542_, lean_object* v_x_543_, lean_object* v_a_544_, lean_object* v_a_545_, lean_object* v_a_546_, lean_object* v_a_547_){
_start:
{
lean_object* v___x_548_; 
v___x_548_ = lp_TensorEngine_TensorEngine_Programs_stG___redArg(v_mat_539_, v_tr_540_, v_00_u03c3_541_, v_00_u03c6_542_, v_x_543_, v_a_544_, v_a_545_, v_a_546_, v_a_547_);
return v___x_548_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_stG___boxed(lean_object* v_M_549_, lean_object* v_mat_550_, lean_object* v_tr_551_, lean_object* v_00_u03c3_552_, lean_object* v_00_u03c6_553_, lean_object* v_x_554_, lean_object* v_a_555_, lean_object* v_a_556_, lean_object* v_a_557_, lean_object* v_a_558_){
_start:
{
lean_object* v_res_559_; 
v_res_559_ = lp_TensorEngine_TensorEngine_Programs_stG(v_M_549_, v_mat_550_, v_tr_551_, v_00_u03c3_552_, v_00_u03c6_553_, v_x_554_, v_a_555_, v_a_556_, v_a_557_, v_a_558_);
lean_dec(v_x_554_);
lean_dec(v_M_549_);
return v_res_559_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___redArg(lean_object* v_mat_560_, lean_object* v_tr_561_, lean_object* v_00_u03c3_562_, lean_object* v_00_u03c6_563_, lean_object* v_k_564_, lean_object* v_00_u03b8_565_, lean_object* v_e_566_, lean_object* v_s_567_){
_start:
{
lean_object* v___x_568_; lean_object* v___x_569_; 
v___x_568_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_newD___redArg___lam__0___closed__0);
v___x_569_ = lp_TensorEngine_TensorEngine_Programs_stG___redArg(v_mat_560_, v_tr_561_, v_00_u03c3_562_, v_00_u03c6_563_, v_k_564_, v_00_u03b8_565_, v_e_566_, v_s_567_, v___x_568_);
return v___x_569_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___redArg___boxed(lean_object* v_mat_570_, lean_object* v_tr_571_, lean_object* v_00_u03c3_572_, lean_object* v_00_u03c6_573_, lean_object* v_k_574_, lean_object* v_00_u03b8_575_, lean_object* v_e_576_, lean_object* v_s_577_){
_start:
{
lean_object* v_res_578_; 
v_res_578_ = lp_TensorEngine_TensorEngine_Programs_zG___redArg(v_mat_570_, v_tr_571_, v_00_u03c3_572_, v_00_u03c6_573_, v_k_574_, v_00_u03b8_575_, v_e_576_, v_s_577_);
lean_dec(v_k_574_);
return v_res_578_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG(lean_object* v_M_579_, lean_object* v_mat_580_, lean_object* v_tr_581_, lean_object* v_00_u03c3_582_, lean_object* v_00_u03c6_583_, lean_object* v_k_584_, lean_object* v_00_u03b8_585_, lean_object* v_e_586_, lean_object* v_s_587_){
_start:
{
lean_object* v___x_588_; 
v___x_588_ = lp_TensorEngine_TensorEngine_Programs_zG___redArg(v_mat_580_, v_tr_581_, v_00_u03c3_582_, v_00_u03c6_583_, v_k_584_, v_00_u03b8_585_, v_e_586_, v_s_587_);
return v___x_588_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_zG___boxed(lean_object* v_M_589_, lean_object* v_mat_590_, lean_object* v_tr_591_, lean_object* v_00_u03c3_592_, lean_object* v_00_u03c6_593_, lean_object* v_k_594_, lean_object* v_00_u03b8_595_, lean_object* v_e_596_, lean_object* v_s_597_){
_start:
{
lean_object* v_res_598_; 
v_res_598_ = lp_TensorEngine_TensorEngine_Programs_zG(v_M_589_, v_mat_590_, v_tr_591_, v_00_u03c3_592_, v_00_u03c6_593_, v_k_594_, v_00_u03b8_595_, v_e_596_, v_s_597_);
lean_dec(v_k_594_);
lean_dec(v_M_589_);
return v_res_598_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Resample(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Resample(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
