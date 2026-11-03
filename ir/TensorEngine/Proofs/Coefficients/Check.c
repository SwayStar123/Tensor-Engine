// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.Check
// Imports: public import Init public meta import Init public import Mathlib.Basic.Real.Basic public import TensorEngine.Proofs.ActLower.CdfCheck public import TensorEngine.Proofs.ActLower.Check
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
uint8_t l_Rat_instDecidableLe(lean_object*, lean_object*);
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* l_Rat_add(lean_object*, lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
uint8_t l_Rat_blt(lean_object*, lean_object*);
lean_object* l_Rat_inv(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_ActLower_bracketOk(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_ActLower_cdfOk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_sqrt_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_sqrt_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_gauss_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_gauss_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_cdf_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_cdf_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_arctan_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_arctan_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_lit_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_lit_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_theta_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_theta_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_add_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_add_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_mul_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_mul_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_neg_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_neg_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_inv_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_inv_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_pi_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_pi_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_atom_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_atom_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_add(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_neg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_mul___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_inv(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_subset(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_subset___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_piInterval;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_atomOk(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_evalI(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_evalI___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_check(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_check___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorIdx(lean_object* v_x_1_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
default: 
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorIdx___boxed(lean_object* v_x_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorIdx(v_x_6_);
lean_dec(v_x_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(lean_object* v_t_8_, lean_object* v_k_9_){
_start:
{
switch(lean_obj_tag(v_t_8_))
{
case 1:
{
uint8_t v_m_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v_m_10_ = lean_ctor_get_uint8(v_t_8_, 0);
lean_dec_ref_known(v_t_8_, 0);
v___x_11_ = lean_box(v_m_10_);
v___x_12_ = lean_apply_1(v_k_9_, v___x_11_);
return v___x_12_;
}
case 2:
{
lean_object* v_m_13_; lean_object* v___x_14_; 
v_m_13_ = lean_ctor_get(v_t_8_, 0);
lean_inc(v_m_13_);
lean_dec_ref_known(v_t_8_, 1);
v___x_14_ = lean_apply_1(v_k_9_, v_m_13_);
return v___x_14_;
}
default: 
{
lean_dec(v_t_8_);
return v_k_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim(lean_object* v_motive_15_, lean_object* v_ctorIdx_16_, lean_object* v_t_17_, lean_object* v_h_18_, lean_object* v_k_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_17_, v_k_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___boxed(lean_object* v_motive_21_, lean_object* v_ctorIdx_22_, lean_object* v_t_23_, lean_object* v_h_24_, lean_object* v_k_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim(v_motive_21_, v_ctorIdx_22_, v_t_23_, v_h_24_, v_k_25_);
lean_dec(v_ctorIdx_22_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_sqrt_elim___redArg(lean_object* v_t_27_, lean_object* v_sqrt_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_27_, v_sqrt_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_sqrt_elim(lean_object* v_motive_30_, lean_object* v_t_31_, lean_object* v_h_32_, lean_object* v_sqrt_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_31_, v_sqrt_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_gauss_elim___redArg(lean_object* v_t_35_, lean_object* v_gauss_36_){
_start:
{
lean_object* v___x_37_; 
v___x_37_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_35_, v_gauss_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_gauss_elim(lean_object* v_motive_38_, lean_object* v_t_39_, lean_object* v_h_40_, lean_object* v_gauss_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_39_, v_gauss_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_cdf_elim___redArg(lean_object* v_t_43_, lean_object* v_cdf_44_){
_start:
{
lean_object* v___x_45_; 
v___x_45_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_43_, v_cdf_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_cdf_elim(lean_object* v_motive_46_, lean_object* v_t_47_, lean_object* v_h_48_, lean_object* v_cdf_49_){
_start:
{
lean_object* v___x_50_; 
v___x_50_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_47_, v_cdf_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_arctan_elim___redArg(lean_object* v_t_51_, lean_object* v_arctan_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_51_, v_arctan_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Atom_arctan_elim(lean_object* v_motive_54_, lean_object* v_t_55_, lean_object* v_h_56_, lean_object* v_arctan_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_TensorEngine_Coefficients_Atom_ctorElim___redArg(v_t_55_, v_arctan_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorIdx(lean_object* v_x_59_){
_start:
{
switch(lean_obj_tag(v_x_59_))
{
case 0:
{
lean_object* v___x_60_; 
v___x_60_ = lean_unsigned_to_nat(0u);
return v___x_60_;
}
case 1:
{
lean_object* v___x_61_; 
v___x_61_ = lean_unsigned_to_nat(1u);
return v___x_61_;
}
case 2:
{
lean_object* v___x_62_; 
v___x_62_ = lean_unsigned_to_nat(2u);
return v___x_62_;
}
case 3:
{
lean_object* v___x_63_; 
v___x_63_ = lean_unsigned_to_nat(3u);
return v___x_63_;
}
case 4:
{
lean_object* v___x_64_; 
v___x_64_ = lean_unsigned_to_nat(4u);
return v___x_64_;
}
case 5:
{
lean_object* v___x_65_; 
v___x_65_ = lean_unsigned_to_nat(5u);
return v___x_65_;
}
case 6:
{
lean_object* v___x_66_; 
v___x_66_ = lean_unsigned_to_nat(6u);
return v___x_66_;
}
default: 
{
lean_object* v___x_67_; 
v___x_67_ = lean_unsigned_to_nat(7u);
return v___x_67_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorIdx___boxed(lean_object* v_x_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorIdx(v_x_68_);
lean_dec(v_x_68_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(lean_object* v_t_70_, lean_object* v_k_71_){
_start:
{
switch(lean_obj_tag(v_t_70_))
{
case 0:
{
lean_object* v_q_72_; lean_object* v___x_73_; 
v_q_72_ = lean_ctor_get(v_t_70_, 0);
lean_inc_ref(v_q_72_);
lean_dec_ref_known(v_t_70_, 1);
v___x_73_ = lean_apply_1(v_k_71_, v_q_72_);
return v___x_73_;
}
case 2:
{
lean_object* v_a_74_; lean_object* v_b_75_; lean_object* v___x_76_; 
v_a_74_ = lean_ctor_get(v_t_70_, 0);
lean_inc(v_a_74_);
v_b_75_ = lean_ctor_get(v_t_70_, 1);
lean_inc(v_b_75_);
lean_dec_ref_known(v_t_70_, 2);
v___x_76_ = lean_apply_2(v_k_71_, v_a_74_, v_b_75_);
return v___x_76_;
}
case 3:
{
lean_object* v_a_77_; lean_object* v_b_78_; lean_object* v___x_79_; 
v_a_77_ = lean_ctor_get(v_t_70_, 0);
lean_inc(v_a_77_);
v_b_78_ = lean_ctor_get(v_t_70_, 1);
lean_inc(v_b_78_);
lean_dec_ref_known(v_t_70_, 2);
v___x_79_ = lean_apply_2(v_k_71_, v_a_77_, v_b_78_);
return v___x_79_;
}
case 6:
{
return v_k_71_;
}
case 7:
{
lean_object* v_k_80_; lean_object* v_a_81_; lean_object* v_out_82_; lean_object* v___x_83_; 
v_k_80_ = lean_ctor_get(v_t_70_, 0);
lean_inc(v_k_80_);
v_a_81_ = lean_ctor_get(v_t_70_, 1);
lean_inc(v_a_81_);
v_out_82_ = lean_ctor_get(v_t_70_, 2);
lean_inc_ref(v_out_82_);
lean_dec_ref_known(v_t_70_, 3);
v___x_83_ = lean_apply_3(v_k_71_, v_k_80_, v_a_81_, v_out_82_);
return v___x_83_;
}
default: 
{
lean_object* v_i_84_; lean_object* v___x_85_; 
v_i_84_ = lean_ctor_get(v_t_70_, 0);
lean_inc(v_i_84_);
lean_dec(v_t_70_);
v___x_85_ = lean_apply_1(v_k_71_, v_i_84_);
return v___x_85_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim(lean_object* v_motive_86_, lean_object* v_ctorIdx_87_, lean_object* v_t_88_, lean_object* v_h_89_, lean_object* v_k_90_){
_start:
{
lean_object* v___x_91_; 
v___x_91_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_88_, v_k_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___boxed(lean_object* v_motive_92_, lean_object* v_ctorIdx_93_, lean_object* v_t_94_, lean_object* v_h_95_, lean_object* v_k_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim(v_motive_92_, v_ctorIdx_93_, v_t_94_, v_h_95_, v_k_96_);
lean_dec(v_ctorIdx_93_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_lit_elim___redArg(lean_object* v_t_98_, lean_object* v_lit_99_){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_98_, v_lit_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_lit_elim(lean_object* v_motive_101_, lean_object* v_t_102_, lean_object* v_h_103_, lean_object* v_lit_104_){
_start:
{
lean_object* v___x_105_; 
v___x_105_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_102_, v_lit_104_);
return v___x_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_theta_elim___redArg(lean_object* v_t_106_, lean_object* v_theta_107_){
_start:
{
lean_object* v___x_108_; 
v___x_108_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_106_, v_theta_107_);
return v___x_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_theta_elim(lean_object* v_motive_109_, lean_object* v_t_110_, lean_object* v_h_111_, lean_object* v_theta_112_){
_start:
{
lean_object* v___x_113_; 
v___x_113_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_110_, v_theta_112_);
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_add_elim___redArg(lean_object* v_t_114_, lean_object* v_add_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_114_, v_add_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_add_elim(lean_object* v_motive_117_, lean_object* v_t_118_, lean_object* v_h_119_, lean_object* v_add_120_){
_start:
{
lean_object* v___x_121_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_118_, v_add_120_);
return v___x_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_mul_elim___redArg(lean_object* v_t_122_, lean_object* v_mul_123_){
_start:
{
lean_object* v___x_124_; 
v___x_124_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_122_, v_mul_123_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_mul_elim(lean_object* v_motive_125_, lean_object* v_t_126_, lean_object* v_h_127_, lean_object* v_mul_128_){
_start:
{
lean_object* v___x_129_; 
v___x_129_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_126_, v_mul_128_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_neg_elim___redArg(lean_object* v_t_130_, lean_object* v_neg_131_){
_start:
{
lean_object* v___x_132_; 
v___x_132_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_130_, v_neg_131_);
return v___x_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_neg_elim(lean_object* v_motive_133_, lean_object* v_t_134_, lean_object* v_h_135_, lean_object* v_neg_136_){
_start:
{
lean_object* v___x_137_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_134_, v_neg_136_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_inv_elim___redArg(lean_object* v_t_138_, lean_object* v_inv_139_){
_start:
{
lean_object* v___x_140_; 
v___x_140_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_138_, v_inv_139_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_inv_elim(lean_object* v_motive_141_, lean_object* v_t_142_, lean_object* v_h_143_, lean_object* v_inv_144_){
_start:
{
lean_object* v___x_145_; 
v___x_145_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_142_, v_inv_144_);
return v___x_145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_pi_elim___redArg(lean_object* v_t_146_, lean_object* v_pi_147_){
_start:
{
lean_object* v___x_148_; 
v___x_148_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_146_, v_pi_147_);
return v___x_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_pi_elim(lean_object* v_motive_149_, lean_object* v_t_150_, lean_object* v_h_151_, lean_object* v_pi_152_){
_start:
{
lean_object* v___x_153_; 
v___x_153_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_150_, v_pi_152_);
return v___x_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_atom_elim___redArg(lean_object* v_t_154_, lean_object* v_atom_155_){
_start:
{
lean_object* v___x_156_; 
v___x_156_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_154_, v_atom_155_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Expr_atom_elim(lean_object* v_motive_157_, lean_object* v_t_158_, lean_object* v_h_159_, lean_object* v_atom_160_){
_start:
{
lean_object* v___x_161_; 
v___x_161_ = lp_TensorEngine_TensorEngine_Coefficients_Expr_ctorElim___redArg(v_t_158_, v_atom_160_);
return v___x_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_add(lean_object* v_a_162_, lean_object* v_b_163_){
_start:
{
lean_object* v_lo_164_; lean_object* v_hi_165_; lean_object* v_lo_166_; lean_object* v_hi_167_; lean_object* v___x_169_; uint8_t v_isShared_170_; uint8_t v_isSharedCheck_176_; 
v_lo_164_ = lean_ctor_get(v_a_162_, 0);
lean_inc_ref(v_lo_164_);
v_hi_165_ = lean_ctor_get(v_a_162_, 1);
lean_inc_ref(v_hi_165_);
lean_dec_ref(v_a_162_);
v_lo_166_ = lean_ctor_get(v_b_163_, 0);
v_hi_167_ = lean_ctor_get(v_b_163_, 1);
v_isSharedCheck_176_ = !lean_is_exclusive(v_b_163_);
if (v_isSharedCheck_176_ == 0)
{
v___x_169_ = v_b_163_;
v_isShared_170_ = v_isSharedCheck_176_;
goto v_resetjp_168_;
}
else
{
lean_inc(v_hi_167_);
lean_inc(v_lo_166_);
lean_dec(v_b_163_);
v___x_169_ = lean_box(0);
v_isShared_170_ = v_isSharedCheck_176_;
goto v_resetjp_168_;
}
v_resetjp_168_:
{
lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_174_; 
v___x_171_ = l_Rat_add(v_lo_164_, v_lo_166_);
v___x_172_ = l_Rat_add(v_hi_165_, v_hi_167_);
if (v_isShared_170_ == 0)
{
lean_ctor_set(v___x_169_, 1, v___x_172_);
lean_ctor_set(v___x_169_, 0, v___x_171_);
v___x_174_ = v___x_169_;
goto v_reusejp_173_;
}
else
{
lean_object* v_reuseFailAlloc_175_; 
v_reuseFailAlloc_175_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_175_, 0, v___x_171_);
lean_ctor_set(v_reuseFailAlloc_175_, 1, v___x_172_);
v___x_174_ = v_reuseFailAlloc_175_;
goto v_reusejp_173_;
}
v_reusejp_173_:
{
return v___x_174_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_neg(lean_object* v_a_177_){
_start:
{
lean_object* v_lo_178_; lean_object* v_hi_179_; lean_object* v___x_181_; uint8_t v_isShared_182_; uint8_t v_isSharedCheck_188_; 
v_lo_178_ = lean_ctor_get(v_a_177_, 0);
v_hi_179_ = lean_ctor_get(v_a_177_, 1);
v_isSharedCheck_188_ = !lean_is_exclusive(v_a_177_);
if (v_isSharedCheck_188_ == 0)
{
v___x_181_ = v_a_177_;
v_isShared_182_ = v_isSharedCheck_188_;
goto v_resetjp_180_;
}
else
{
lean_inc(v_hi_179_);
lean_inc(v_lo_178_);
lean_dec(v_a_177_);
v___x_181_ = lean_box(0);
v_isShared_182_ = v_isSharedCheck_188_;
goto v_resetjp_180_;
}
v_resetjp_180_:
{
lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_186_; 
v___x_183_ = l_Rat_neg(v_hi_179_);
v___x_184_ = l_Rat_neg(v_lo_178_);
if (v_isShared_182_ == 0)
{
lean_ctor_set(v___x_181_, 1, v___x_184_);
lean_ctor_set(v___x_181_, 0, v___x_183_);
v___x_186_ = v___x_181_;
goto v_reusejp_185_;
}
else
{
lean_object* v_reuseFailAlloc_187_; 
v_reuseFailAlloc_187_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_187_, 0, v___x_183_);
lean_ctor_set(v_reuseFailAlloc_187_, 1, v___x_184_);
v___x_186_ = v_reuseFailAlloc_187_;
goto v_reusejp_185_;
}
v_reusejp_185_:
{
return v___x_186_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_mul(lean_object* v_a_189_, lean_object* v_b_190_){
_start:
{
lean_object* v___y_192_; lean_object* v___y_193_; lean_object* v___y_194_; lean_object* v___y_199_; lean_object* v___y_200_; lean_object* v___y_201_; lean_object* v___y_202_; lean_object* v_lo_204_; lean_object* v_hi_205_; lean_object* v_lo_206_; lean_object* v_hi_207_; lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___y_211_; lean_object* v___y_212_; lean_object* v___y_213_; lean_object* v___y_216_; lean_object* v___y_217_; lean_object* v___y_218_; lean_object* v___y_219_; lean_object* v___y_222_; uint8_t v___x_226_; 
v_lo_204_ = lean_ctor_get(v_a_189_, 0);
v_hi_205_ = lean_ctor_get(v_a_189_, 1);
v_lo_206_ = lean_ctor_get(v_b_190_, 0);
lean_inc_ref_n(v_lo_206_, 2);
v_hi_207_ = lean_ctor_get(v_b_190_, 1);
lean_inc_ref_n(v_hi_207_, 2);
lean_dec_ref(v_b_190_);
v___x_208_ = l_Rat_mul(v_lo_204_, v_lo_206_);
v___x_209_ = l_Rat_mul(v_lo_204_, v_hi_207_);
lean_inc_ref(v___x_209_);
lean_inc_ref(v___x_208_);
v___x_226_ = l_Rat_instDecidableLe(v___x_208_, v___x_209_);
if (v___x_226_ == 0)
{
lean_inc_ref(v___x_209_);
v___y_222_ = v___x_209_;
goto v___jp_221_;
}
else
{
lean_inc_ref(v___x_208_);
v___y_222_ = v___x_208_;
goto v___jp_221_;
}
v___jp_191_:
{
uint8_t v___x_195_; 
lean_inc_ref(v___y_194_);
lean_inc_ref(v___y_192_);
v___x_195_ = l_Rat_instDecidableLe(v___y_192_, v___y_194_);
if (v___x_195_ == 0)
{
lean_object* v___x_196_; 
lean_dec_ref(v___y_194_);
v___x_196_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_196_, 0, v___y_193_);
lean_ctor_set(v___x_196_, 1, v___y_192_);
return v___x_196_;
}
else
{
lean_object* v___x_197_; 
lean_dec_ref(v___y_192_);
v___x_197_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_197_, 0, v___y_193_);
lean_ctor_set(v___x_197_, 1, v___y_194_);
return v___x_197_;
}
}
v___jp_198_:
{
uint8_t v___x_203_; 
lean_inc_ref(v___y_199_);
lean_inc_ref(v___y_200_);
v___x_203_ = l_Rat_instDecidableLe(v___y_200_, v___y_199_);
if (v___x_203_ == 0)
{
lean_dec_ref(v___y_199_);
v___y_192_ = v___y_202_;
v___y_193_ = v___y_201_;
v___y_194_ = v___y_200_;
goto v___jp_191_;
}
else
{
lean_dec_ref(v___y_200_);
v___y_192_ = v___y_202_;
v___y_193_ = v___y_201_;
v___y_194_ = v___y_199_;
goto v___jp_191_;
}
}
v___jp_210_:
{
uint8_t v___x_214_; 
lean_inc_ref(v___x_209_);
lean_inc_ref(v___x_208_);
v___x_214_ = l_Rat_instDecidableLe(v___x_208_, v___x_209_);
if (v___x_214_ == 0)
{
lean_dec_ref(v___x_209_);
v___y_199_ = v___y_211_;
v___y_200_ = v___y_212_;
v___y_201_ = v___y_213_;
v___y_202_ = v___x_208_;
goto v___jp_198_;
}
else
{
lean_dec_ref(v___x_208_);
v___y_199_ = v___y_211_;
v___y_200_ = v___y_212_;
v___y_201_ = v___y_213_;
v___y_202_ = v___x_209_;
goto v___jp_198_;
}
}
v___jp_215_:
{
uint8_t v___x_220_; 
lean_inc_ref(v___y_219_);
lean_inc_ref(v___y_218_);
v___x_220_ = l_Rat_instDecidableLe(v___y_218_, v___y_219_);
if (v___x_220_ == 0)
{
lean_dec_ref(v___y_218_);
v___y_211_ = v___y_216_;
v___y_212_ = v___y_217_;
v___y_213_ = v___y_219_;
goto v___jp_210_;
}
else
{
lean_dec_ref(v___y_219_);
v___y_211_ = v___y_216_;
v___y_212_ = v___y_217_;
v___y_213_ = v___y_218_;
goto v___jp_210_;
}
}
v___jp_221_:
{
lean_object* v___x_223_; lean_object* v___x_224_; uint8_t v___x_225_; 
v___x_223_ = l_Rat_mul(v_hi_205_, v_lo_206_);
v___x_224_ = l_Rat_mul(v_hi_205_, v_hi_207_);
lean_inc_ref(v___x_224_);
lean_inc_ref(v___x_223_);
v___x_225_ = l_Rat_instDecidableLe(v___x_223_, v___x_224_);
if (v___x_225_ == 0)
{
lean_inc_ref(v___x_224_);
v___y_216_ = v___x_224_;
v___y_217_ = v___x_223_;
v___y_218_ = v___y_222_;
v___y_219_ = v___x_224_;
goto v___jp_215_;
}
else
{
lean_inc_ref(v___x_223_);
v___y_216_ = v___x_224_;
v___y_217_ = v___x_223_;
v___y_218_ = v___y_222_;
v___y_219_ = v___x_223_;
goto v___jp_215_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_mul___boxed(lean_object* v_a_227_, lean_object* v_b_228_){
_start:
{
lean_object* v_res_229_; 
v_res_229_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_mul(v_a_227_, v_b_228_);
lean_dec_ref(v_a_227_);
return v_res_229_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0(void){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; 
v___x_230_ = lean_unsigned_to_nat(0u);
v___x_231_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_230_);
return v___x_231_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero(lean_object* v_a_232_){
_start:
{
lean_object* v_lo_233_; lean_object* v_hi_234_; lean_object* v___x_235_; uint8_t v___x_236_; 
v_lo_233_ = lean_ctor_get(v_a_232_, 0);
lean_inc_ref(v_lo_233_);
v_hi_234_ = lean_ctor_get(v_a_232_, 1);
lean_inc_ref(v_hi_234_);
lean_dec_ref(v_a_232_);
v___x_235_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0);
v___x_236_ = l_Rat_blt(v___x_235_, v_lo_233_);
if (v___x_236_ == 0)
{
uint8_t v___x_237_; 
v___x_237_ = l_Rat_blt(v_hi_234_, v___x_235_);
return v___x_237_;
}
else
{
lean_dec_ref(v_hi_234_);
return v___x_236_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___boxed(lean_object* v_a_238_){
_start:
{
uint8_t v_res_239_; lean_object* v_r_240_; 
v_res_239_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero(v_a_238_);
v_r_240_ = lean_box(v_res_239_);
return v_r_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_inv(lean_object* v_a_241_){
_start:
{
uint8_t v___x_242_; 
lean_inc_ref(v_a_241_);
v___x_242_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero(v_a_241_);
if (v___x_242_ == 0)
{
lean_object* v___x_243_; 
lean_dec_ref(v_a_241_);
v___x_243_ = lean_box(0);
return v___x_243_;
}
else
{
lean_object* v_lo_244_; lean_object* v_hi_245_; lean_object* v___x_247_; uint8_t v_isShared_248_; uint8_t v_isSharedCheck_255_; 
v_lo_244_ = lean_ctor_get(v_a_241_, 0);
v_hi_245_ = lean_ctor_get(v_a_241_, 1);
v_isSharedCheck_255_ = !lean_is_exclusive(v_a_241_);
if (v_isSharedCheck_255_ == 0)
{
v___x_247_ = v_a_241_;
v_isShared_248_ = v_isSharedCheck_255_;
goto v_resetjp_246_;
}
else
{
lean_inc(v_hi_245_);
lean_inc(v_lo_244_);
lean_dec(v_a_241_);
v___x_247_ = lean_box(0);
v_isShared_248_ = v_isSharedCheck_255_;
goto v_resetjp_246_;
}
v_resetjp_246_:
{
lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_252_; 
v___x_249_ = l_Rat_inv(v_hi_245_);
v___x_250_ = l_Rat_inv(v_lo_244_);
if (v_isShared_248_ == 0)
{
lean_ctor_set(v___x_247_, 1, v___x_250_);
lean_ctor_set(v___x_247_, 0, v___x_249_);
v___x_252_ = v___x_247_;
goto v_reusejp_251_;
}
else
{
lean_object* v_reuseFailAlloc_254_; 
v_reuseFailAlloc_254_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_254_, 0, v___x_249_);
lean_ctor_set(v_reuseFailAlloc_254_, 1, v___x_250_);
v___x_252_ = v_reuseFailAlloc_254_;
goto v_reusejp_251_;
}
v_reusejp_251_:
{
lean_object* v___x_253_; 
v___x_253_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_253_, 0, v___x_252_);
return v___x_253_;
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_subset(lean_object* v_a_256_, lean_object* v_b_257_){
_start:
{
lean_object* v_lo_258_; lean_object* v_hi_259_; lean_object* v_lo_260_; lean_object* v_hi_261_; uint8_t v___x_262_; 
v_lo_258_ = lean_ctor_get(v_b_257_, 0);
lean_inc_ref(v_lo_258_);
v_hi_259_ = lean_ctor_get(v_b_257_, 1);
lean_inc_ref(v_hi_259_);
lean_dec_ref(v_b_257_);
v_lo_260_ = lean_ctor_get(v_a_256_, 0);
lean_inc_ref(v_lo_260_);
v_hi_261_ = lean_ctor_get(v_a_256_, 1);
lean_inc_ref(v_hi_261_);
lean_dec_ref(v_a_256_);
v___x_262_ = l_Rat_instDecidableLe(v_lo_258_, v_lo_260_);
if (v___x_262_ == 0)
{
lean_dec_ref(v_hi_261_);
lean_dec_ref(v_hi_259_);
return v___x_262_;
}
else
{
uint8_t v___x_263_; 
v___x_263_ = l_Rat_instDecidableLe(v_hi_261_, v_hi_259_);
return v___x_263_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_subset___boxed(lean_object* v_a_264_, lean_object* v_b_265_){
_start:
{
uint8_t v_res_266_; lean_object* v_r_267_; 
v_res_266_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_subset(v_a_264_, v_b_265_);
v_r_267_ = lean_box(v_res_266_);
return v_r_267_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0(void){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_268_ = lean_unsigned_to_nat(3141592u);
v___x_269_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_268_);
return v___x_269_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1(void){
_start:
{
lean_object* v___x_270_; lean_object* v___x_271_; 
v___x_270_ = lean_unsigned_to_nat(1000000u);
v___x_271_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_270_);
return v___x_271_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2(void){
_start:
{
lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; 
v___x_272_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1);
v___x_273_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__0);
v___x_274_ = l_Rat_div(v___x_273_, v___x_272_);
return v___x_274_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3(void){
_start:
{
lean_object* v___x_275_; lean_object* v___x_276_; 
v___x_275_ = lean_unsigned_to_nat(3141593u);
v___x_276_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_275_);
return v___x_276_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4(void){
_start:
{
lean_object* v___x_277_; lean_object* v___x_278_; lean_object* v___x_279_; 
v___x_277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__1);
v___x_278_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__3);
v___x_279_ = l_Rat_div(v___x_278_, v___x_277_);
return v___x_279_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5(void){
_start:
{
lean_object* v___x_280_; lean_object* v___x_281_; lean_object* v___x_282_; 
v___x_280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__4);
v___x_281_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__2);
v___x_282_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_282_, 0, v___x_281_);
lean_ctor_set(v___x_282_, 1, v___x_280_);
return v___x_282_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval(void){
_start:
{
lean_object* v___x_283_; 
v___x_283_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5, &lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5_once, _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval___closed__5);
return v___x_283_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0(void){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; 
v___x_284_ = lean_unsigned_to_nat(15708u);
v___x_285_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_284_);
return v___x_285_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1(void){
_start:
{
lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_286_ = lean_unsigned_to_nat(10000u);
v___x_287_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_286_);
return v___x_287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2(void){
_start:
{
lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__1);
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__0);
v___x_290_ = l_Rat_div(v___x_289_, v___x_288_);
return v___x_290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3(void){
_start:
{
lean_object* v___x_291_; lean_object* v___x_292_; 
v___x_291_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2);
v___x_292_ = l_Rat_neg(v___x_291_);
return v___x_292_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4(void){
_start:
{
lean_object* v___x_293_; lean_object* v___x_294_; 
v___x_293_ = lean_unsigned_to_nat(1u);
v___x_294_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_293_);
return v___x_294_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_atomOk(lean_object* v_x_295_, lean_object* v_x_296_, lean_object* v_x_297_){
_start:
{
switch(lean_obj_tag(v_x_295_))
{
case 0:
{
lean_object* v_lo_298_; lean_object* v_hi_299_; uint8_t v___y_301_; lean_object* v___x_307_; uint8_t v___x_308_; 
v_lo_298_ = lean_ctor_get(v_x_297_, 0);
lean_inc_ref_n(v_lo_298_, 2);
v_hi_299_ = lean_ctor_get(v_x_297_, 1);
lean_inc_ref(v_hi_299_);
lean_dec_ref(v_x_297_);
v___x_307_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0);
v___x_308_ = l_Rat_instDecidableLe(v_lo_298_, v___x_307_);
if (v___x_308_ == 0)
{
lean_object* v_lo_309_; lean_object* v___x_310_; uint8_t v___x_311_; 
v_lo_309_ = lean_ctor_get(v_x_296_, 0);
lean_inc_ref(v_lo_298_);
v___x_310_ = l_Rat_mul(v_lo_298_, v_lo_298_);
lean_dec_ref(v_lo_298_);
lean_inc_ref(v_lo_309_);
v___x_311_ = l_Rat_instDecidableLe(v___x_310_, v_lo_309_);
v___y_301_ = v___x_311_;
goto v___jp_300_;
}
else
{
lean_dec_ref(v_lo_298_);
v___y_301_ = v___x_308_;
goto v___jp_300_;
}
v___jp_300_:
{
if (v___y_301_ == 0)
{
lean_dec_ref(v_hi_299_);
lean_dec_ref(v_x_296_);
return v___y_301_;
}
else
{
lean_object* v___x_302_; uint8_t v___x_303_; 
v___x_302_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0);
lean_inc_ref(v_hi_299_);
v___x_303_ = l_Rat_instDecidableLe(v___x_302_, v_hi_299_);
if (v___x_303_ == 0)
{
lean_dec_ref(v_hi_299_);
lean_dec_ref(v_x_296_);
return v___x_303_;
}
else
{
lean_object* v_hi_304_; lean_object* v___x_305_; uint8_t v___x_306_; 
v_hi_304_ = lean_ctor_get(v_x_296_, 1);
lean_inc_ref(v_hi_304_);
lean_dec_ref(v_x_296_);
lean_inc_ref(v_hi_299_);
v___x_305_ = l_Rat_mul(v_hi_299_, v_hi_299_);
lean_dec_ref(v_hi_299_);
v___x_306_ = l_Rat_instDecidableLe(v_hi_304_, v___x_305_);
return v___x_306_;
}
}
}
}
case 1:
{
uint8_t v_m_312_; lean_object* v_lo_313_; lean_object* v_hi_314_; lean_object* v_lo_315_; lean_object* v_hi_316_; uint8_t v___x_317_; 
v_m_312_ = lean_ctor_get_uint8(v_x_295_, 0);
v_lo_313_ = lean_ctor_get(v_x_296_, 0);
lean_inc_ref(v_lo_313_);
v_hi_314_ = lean_ctor_get(v_x_296_, 1);
lean_inc_ref(v_hi_314_);
lean_dec_ref(v_x_296_);
v_lo_315_ = lean_ctor_get(v_x_297_, 0);
lean_inc_ref(v_lo_315_);
v_hi_316_ = lean_ctor_get(v_x_297_, 1);
lean_inc_ref(v_hi_316_);
lean_dec_ref(v_x_297_);
v___x_317_ = lp_TensorEngine_TensorEngine_ActLower_bracketOk(v_m_312_, v_lo_313_, v_hi_314_, v_lo_315_, v_hi_316_);
return v___x_317_;
}
case 2:
{
lean_object* v_m_318_; lean_object* v_lo_319_; lean_object* v_hi_320_; lean_object* v_lo_321_; lean_object* v_hi_322_; uint8_t v___x_323_; 
v_m_318_ = lean_ctor_get(v_x_295_, 0);
v_lo_319_ = lean_ctor_get(v_x_296_, 0);
lean_inc_ref(v_lo_319_);
v_hi_320_ = lean_ctor_get(v_x_296_, 1);
lean_inc_ref(v_hi_320_);
lean_dec_ref(v_x_296_);
v_lo_321_ = lean_ctor_get(v_x_297_, 0);
lean_inc_ref(v_lo_321_);
v_hi_322_ = lean_ctor_get(v_x_297_, 1);
lean_inc_ref(v_hi_322_);
lean_dec_ref(v_x_297_);
v___x_323_ = lp_TensorEngine_TensorEngine_ActLower_cdfOk(v_m_318_, v_lo_319_, v_hi_320_, v_lo_321_, v_hi_322_);
return v___x_323_;
}
default: 
{
lean_object* v_lo_324_; lean_object* v_hi_325_; uint8_t v___y_327_; lean_object* v___x_335_; uint8_t v___x_336_; 
v_lo_324_ = lean_ctor_get(v_x_297_, 0);
lean_inc_ref_n(v_lo_324_, 2);
v_hi_325_ = lean_ctor_get(v_x_297_, 1);
lean_inc_ref(v_hi_325_);
lean_dec_ref(v_x_297_);
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__3);
v___x_336_ = l_Rat_instDecidableLe(v_lo_324_, v___x_335_);
if (v___x_336_ == 0)
{
lean_object* v_lo_337_; lean_object* v___x_338_; uint8_t v___x_339_; 
v_lo_337_ = lean_ctor_get(v_x_296_, 0);
v___x_338_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0);
lean_inc_ref(v_lo_337_);
v___x_339_ = l_Rat_instDecidableLe(v___x_338_, v_lo_337_);
if (v___x_339_ == 0)
{
lean_dec_ref(v_lo_324_);
v___y_327_ = v___x_339_;
goto v___jp_326_;
}
else
{
uint8_t v___x_340_; 
lean_inc_ref(v_lo_324_);
v___x_340_ = l_Rat_instDecidableLe(v_lo_324_, v___x_338_);
if (v___x_340_ == 0)
{
lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; uint8_t v___x_345_; 
v___x_341_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__4);
lean_inc_ref_n(v_lo_337_, 2);
v___x_342_ = l_Rat_mul(v_lo_337_, v_lo_337_);
v___x_343_ = l_Rat_add(v___x_341_, v___x_342_);
v___x_344_ = l_Rat_mul(v_lo_324_, v___x_343_);
lean_dec_ref(v_lo_324_);
v___x_345_ = l_Rat_instDecidableLe(v___x_344_, v_lo_337_);
v___y_327_ = v___x_345_;
goto v___jp_326_;
}
else
{
lean_dec_ref(v_lo_324_);
v___y_327_ = v___x_340_;
goto v___jp_326_;
}
}
}
else
{
lean_dec_ref(v_lo_324_);
v___y_327_ = v___x_336_;
goto v___jp_326_;
}
v___jp_326_:
{
if (v___y_327_ == 0)
{
lean_dec_ref(v_hi_325_);
lean_dec_ref(v_x_296_);
return v___y_327_;
}
else
{
lean_object* v___x_328_; uint8_t v___x_329_; 
v___x_328_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2, &lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_Coefficients_atomOk___closed__2);
lean_inc_ref(v_hi_325_);
v___x_329_ = l_Rat_instDecidableLe(v___x_328_, v_hi_325_);
if (v___x_329_ == 0)
{
lean_object* v_lo_330_; lean_object* v_hi_331_; lean_object* v___x_332_; uint8_t v___x_333_; 
v_lo_330_ = lean_ctor_get(v_x_296_, 0);
lean_inc_ref(v_lo_330_);
v_hi_331_ = lean_ctor_get(v_x_296_, 1);
lean_inc_ref(v_hi_331_);
lean_dec_ref(v_x_296_);
v___x_332_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero___closed__0);
v___x_333_ = l_Rat_instDecidableLe(v___x_332_, v_lo_330_);
if (v___x_333_ == 0)
{
lean_dec_ref(v_hi_331_);
lean_dec_ref(v_hi_325_);
return v___x_333_;
}
else
{
uint8_t v___x_334_; 
v___x_334_ = l_Rat_instDecidableLe(v_hi_331_, v_hi_325_);
return v___x_334_;
}
}
else
{
lean_dec_ref(v_hi_325_);
lean_dec_ref(v_x_296_);
return v___x_329_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_atomOk___boxed(lean_object* v_x_346_, lean_object* v_x_347_, lean_object* v_x_348_){
_start:
{
uint8_t v_res_349_; lean_object* v_r_350_; 
v_res_349_ = lp_TensorEngine_TensorEngine_Coefficients_atomOk(v_x_346_, v_x_347_, v_x_348_);
lean_dec(v_x_346_);
v_r_350_ = lean_box(v_res_349_);
return v_r_350_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0(void){
_start:
{
lean_object* v___x_351_; lean_object* v___x_352_; 
v___x_351_ = lp_TensorEngine_TensorEngine_Coefficients_piInterval;
v___x_352_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_352_, 0, v___x_351_);
return v___x_352_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_evalI(lean_object* v_box_353_, lean_object* v_x_354_){
_start:
{
switch(lean_obj_tag(v_x_354_))
{
case 0:
{
lean_object* v_q_355_; lean_object* v___x_357_; uint8_t v_isShared_358_; uint8_t v_isSharedCheck_363_; 
v_q_355_ = lean_ctor_get(v_x_354_, 0);
v_isSharedCheck_363_ = !lean_is_exclusive(v_x_354_);
if (v_isSharedCheck_363_ == 0)
{
v___x_357_ = v_x_354_;
v_isShared_358_ = v_isSharedCheck_363_;
goto v_resetjp_356_;
}
else
{
lean_inc(v_q_355_);
lean_dec(v_x_354_);
v___x_357_ = lean_box(0);
v_isShared_358_ = v_isSharedCheck_363_;
goto v_resetjp_356_;
}
v_resetjp_356_:
{
lean_object* v___x_359_; lean_object* v___x_361_; 
lean_inc_ref(v_q_355_);
v___x_359_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_359_, 0, v_q_355_);
lean_ctor_set(v___x_359_, 1, v_q_355_);
if (v_isShared_358_ == 0)
{
lean_ctor_set_tag(v___x_357_, 1);
lean_ctor_set(v___x_357_, 0, v___x_359_);
v___x_361_ = v___x_357_;
goto v_reusejp_360_;
}
else
{
lean_object* v_reuseFailAlloc_362_; 
v_reuseFailAlloc_362_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_362_, 0, v___x_359_);
v___x_361_ = v_reuseFailAlloc_362_;
goto v_reusejp_360_;
}
v_reusejp_360_:
{
return v___x_361_;
}
}
}
case 1:
{
lean_object* v_i_364_; lean_object* v___x_365_; 
v_i_364_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_i_364_);
lean_dec_ref_known(v_x_354_, 1);
v___x_365_ = l_List_get_x3fInternal___redArg(v_box_353_, v_i_364_);
return v___x_365_;
}
case 2:
{
lean_object* v_a_366_; lean_object* v_b_367_; lean_object* v___x_368_; 
v_a_366_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_a_366_);
v_b_367_ = lean_ctor_get(v_x_354_, 1);
lean_inc(v_b_367_);
lean_dec_ref_known(v_x_354_, 2);
v___x_368_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_a_366_);
if (lean_obj_tag(v___x_368_) == 0)
{
lean_dec(v_b_367_);
return v___x_368_;
}
else
{
lean_object* v_val_369_; lean_object* v___x_370_; 
v_val_369_ = lean_ctor_get(v___x_368_, 0);
lean_inc(v_val_369_);
lean_dec_ref_known(v___x_368_, 1);
v___x_370_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_b_367_);
if (lean_obj_tag(v___x_370_) == 0)
{
lean_dec(v_val_369_);
return v___x_370_;
}
else
{
lean_object* v_val_371_; lean_object* v___x_373_; uint8_t v_isShared_374_; uint8_t v_isSharedCheck_379_; 
v_val_371_ = lean_ctor_get(v___x_370_, 0);
v_isSharedCheck_379_ = !lean_is_exclusive(v___x_370_);
if (v_isSharedCheck_379_ == 0)
{
v___x_373_ = v___x_370_;
v_isShared_374_ = v_isSharedCheck_379_;
goto v_resetjp_372_;
}
else
{
lean_inc(v_val_371_);
lean_dec(v___x_370_);
v___x_373_ = lean_box(0);
v_isShared_374_ = v_isSharedCheck_379_;
goto v_resetjp_372_;
}
v_resetjp_372_:
{
lean_object* v___x_375_; lean_object* v___x_377_; 
v___x_375_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_add(v_val_369_, v_val_371_);
if (v_isShared_374_ == 0)
{
lean_ctor_set(v___x_373_, 0, v___x_375_);
v___x_377_ = v___x_373_;
goto v_reusejp_376_;
}
else
{
lean_object* v_reuseFailAlloc_378_; 
v_reuseFailAlloc_378_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_378_, 0, v___x_375_);
v___x_377_ = v_reuseFailAlloc_378_;
goto v_reusejp_376_;
}
v_reusejp_376_:
{
return v___x_377_;
}
}
}
}
}
case 3:
{
lean_object* v_a_380_; lean_object* v_b_381_; lean_object* v___x_382_; 
v_a_380_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_a_380_);
v_b_381_ = lean_ctor_get(v_x_354_, 1);
lean_inc(v_b_381_);
lean_dec_ref_known(v_x_354_, 2);
v___x_382_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_a_380_);
if (lean_obj_tag(v___x_382_) == 0)
{
lean_dec(v_b_381_);
return v___x_382_;
}
else
{
lean_object* v_val_383_; lean_object* v___x_384_; 
v_val_383_ = lean_ctor_get(v___x_382_, 0);
lean_inc(v_val_383_);
lean_dec_ref_known(v___x_382_, 1);
v___x_384_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_b_381_);
if (lean_obj_tag(v___x_384_) == 0)
{
lean_dec(v_val_383_);
return v___x_384_;
}
else
{
lean_object* v_val_385_; lean_object* v___x_387_; uint8_t v_isShared_388_; uint8_t v_isSharedCheck_393_; 
v_val_385_ = lean_ctor_get(v___x_384_, 0);
v_isSharedCheck_393_ = !lean_is_exclusive(v___x_384_);
if (v_isSharedCheck_393_ == 0)
{
v___x_387_ = v___x_384_;
v_isShared_388_ = v_isSharedCheck_393_;
goto v_resetjp_386_;
}
else
{
lean_inc(v_val_385_);
lean_dec(v___x_384_);
v___x_387_ = lean_box(0);
v_isShared_388_ = v_isSharedCheck_393_;
goto v_resetjp_386_;
}
v_resetjp_386_:
{
lean_object* v___x_389_; lean_object* v___x_391_; 
v___x_389_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_mul(v_val_383_, v_val_385_);
lean_dec(v_val_383_);
if (v_isShared_388_ == 0)
{
lean_ctor_set(v___x_387_, 0, v___x_389_);
v___x_391_ = v___x_387_;
goto v_reusejp_390_;
}
else
{
lean_object* v_reuseFailAlloc_392_; 
v_reuseFailAlloc_392_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_392_, 0, v___x_389_);
v___x_391_ = v_reuseFailAlloc_392_;
goto v_reusejp_390_;
}
v_reusejp_390_:
{
return v___x_391_;
}
}
}
}
}
case 4:
{
lean_object* v_a_394_; lean_object* v___x_395_; 
v_a_394_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_a_394_);
lean_dec_ref_known(v_x_354_, 1);
v___x_395_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_a_394_);
if (lean_obj_tag(v___x_395_) == 0)
{
return v___x_395_;
}
else
{
lean_object* v_val_396_; lean_object* v___x_398_; uint8_t v_isShared_399_; uint8_t v_isSharedCheck_404_; 
v_val_396_ = lean_ctor_get(v___x_395_, 0);
v_isSharedCheck_404_ = !lean_is_exclusive(v___x_395_);
if (v_isSharedCheck_404_ == 0)
{
v___x_398_ = v___x_395_;
v_isShared_399_ = v_isSharedCheck_404_;
goto v_resetjp_397_;
}
else
{
lean_inc(v_val_396_);
lean_dec(v___x_395_);
v___x_398_ = lean_box(0);
v_isShared_399_ = v_isSharedCheck_404_;
goto v_resetjp_397_;
}
v_resetjp_397_:
{
lean_object* v___x_400_; lean_object* v___x_402_; 
v___x_400_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_neg(v_val_396_);
if (v_isShared_399_ == 0)
{
lean_ctor_set(v___x_398_, 0, v___x_400_);
v___x_402_ = v___x_398_;
goto v_reusejp_401_;
}
else
{
lean_object* v_reuseFailAlloc_403_; 
v_reuseFailAlloc_403_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_403_, 0, v___x_400_);
v___x_402_ = v_reuseFailAlloc_403_;
goto v_reusejp_401_;
}
v_reusejp_401_:
{
return v___x_402_;
}
}
}
}
case 5:
{
lean_object* v_a_405_; lean_object* v___x_406_; 
v_a_405_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_a_405_);
lean_dec_ref_known(v_x_354_, 1);
v___x_406_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_a_405_);
if (lean_obj_tag(v___x_406_) == 0)
{
return v___x_406_;
}
else
{
lean_object* v_val_407_; lean_object* v___x_408_; 
v_val_407_ = lean_ctor_get(v___x_406_, 0);
lean_inc(v_val_407_);
lean_dec_ref_known(v___x_406_, 1);
v___x_408_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_inv(v_val_407_);
return v___x_408_;
}
}
case 6:
{
lean_object* v___x_409_; 
v___x_409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0, &lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0_once, _init_lp_TensorEngine_TensorEngine_Coefficients_evalI___closed__0);
return v___x_409_;
}
default: 
{
lean_object* v_k_410_; lean_object* v_a_411_; lean_object* v_out_412_; lean_object* v___x_413_; 
v_k_410_ = lean_ctor_get(v_x_354_, 0);
lean_inc(v_k_410_);
v_a_411_ = lean_ctor_get(v_x_354_, 1);
lean_inc(v_a_411_);
v_out_412_ = lean_ctor_get(v_x_354_, 2);
lean_inc_ref(v_out_412_);
lean_dec_ref_known(v_x_354_, 3);
v___x_413_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_353_, v_a_411_);
if (lean_obj_tag(v___x_413_) == 0)
{
lean_dec_ref(v_out_412_);
lean_dec(v_k_410_);
return v___x_413_;
}
else
{
lean_object* v_val_414_; lean_object* v___x_416_; uint8_t v_isShared_417_; uint8_t v_isSharedCheck_423_; 
v_val_414_ = lean_ctor_get(v___x_413_, 0);
v_isSharedCheck_423_ = !lean_is_exclusive(v___x_413_);
if (v_isSharedCheck_423_ == 0)
{
v___x_416_ = v___x_413_;
v_isShared_417_ = v_isSharedCheck_423_;
goto v_resetjp_415_;
}
else
{
lean_inc(v_val_414_);
lean_dec(v___x_413_);
v___x_416_ = lean_box(0);
v_isShared_417_ = v_isSharedCheck_423_;
goto v_resetjp_415_;
}
v_resetjp_415_:
{
uint8_t v___x_418_; 
lean_inc_ref(v_out_412_);
v___x_418_ = lp_TensorEngine_TensorEngine_Coefficients_atomOk(v_k_410_, v_val_414_, v_out_412_);
lean_dec(v_k_410_);
if (v___x_418_ == 0)
{
lean_object* v___x_419_; 
lean_del_object(v___x_416_);
lean_dec_ref(v_out_412_);
v___x_419_ = lean_box(0);
return v___x_419_;
}
else
{
lean_object* v___x_421_; 
if (v_isShared_417_ == 0)
{
lean_ctor_set(v___x_416_, 0, v_out_412_);
v___x_421_ = v___x_416_;
goto v_reusejp_420_;
}
else
{
lean_object* v_reuseFailAlloc_422_; 
v_reuseFailAlloc_422_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_422_, 0, v_out_412_);
v___x_421_ = v_reuseFailAlloc_422_;
goto v_reusejp_420_;
}
v_reusejp_420_:
{
return v___x_421_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_evalI___boxed(lean_object* v_box_424_, lean_object* v_x_425_){
_start:
{
lean_object* v_res_426_; 
v_res_426_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_424_, v_x_425_);
lean_dec(v_box_424_);
return v_res_426_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty(lean_object* v_a_427_){
_start:
{
lean_object* v_lo_428_; lean_object* v_hi_429_; uint8_t v___x_430_; 
v_lo_428_ = lean_ctor_get(v_a_427_, 0);
lean_inc_ref(v_lo_428_);
v_hi_429_ = lean_ctor_get(v_a_427_, 1);
lean_inc_ref(v_hi_429_);
lean_dec_ref(v_a_427_);
v___x_430_ = l_Rat_instDecidableLe(v_lo_428_, v_hi_429_);
return v___x_430_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty___boxed(lean_object* v_a_431_){
_start:
{
uint8_t v_res_432_; lean_object* v_r_433_; 
v_res_432_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty(v_a_431_);
v_r_433_ = lean_box(v_res_432_);
return v_r_433_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1(lean_object* v_c_434_, lean_object* v_x_435_){
_start:
{
if (lean_obj_tag(v_x_435_) == 0)
{
uint8_t v___x_436_; 
v___x_436_ = 1;
return v___x_436_;
}
else
{
lean_object* v_head_437_; lean_object* v_tail_438_; uint8_t v___y_440_; lean_object* v_box_442_; lean_object* v_expr_443_; lean_object* v_bound_444_; lean_object* v___x_445_; 
v_head_437_ = lean_ctor_get(v_x_435_, 0);
lean_inc(v_head_437_);
v_tail_438_ = lean_ctor_get(v_x_435_, 1);
lean_inc(v_tail_438_);
lean_dec_ref_known(v_x_435_, 2);
v_box_442_ = lean_ctor_get(v_c_434_, 1);
v_expr_443_ = lean_ctor_get(v_head_437_, 1);
lean_inc(v_expr_443_);
v_bound_444_ = lean_ctor_get(v_head_437_, 2);
lean_inc_ref(v_bound_444_);
lean_dec(v_head_437_);
v___x_445_ = lp_TensorEngine_TensorEngine_Coefficients_evalI(v_box_442_, v_expr_443_);
if (lean_obj_tag(v___x_445_) == 0)
{
uint8_t v___x_446_; 
lean_dec_ref(v_bound_444_);
lean_dec(v_tail_438_);
v___x_446_ = 0;
return v___x_446_;
}
else
{
lean_object* v_val_447_; uint8_t v___x_448_; 
v_val_447_ = lean_ctor_get(v___x_445_, 0);
lean_inc(v_val_447_);
lean_dec_ref_known(v___x_445_, 1);
lean_inc_ref(v_bound_444_);
v___x_448_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_subset(v_val_447_, v_bound_444_);
if (v___x_448_ == 0)
{
lean_dec_ref(v_bound_444_);
v___y_440_ = v___x_448_;
goto v___jp_439_;
}
else
{
uint8_t v___x_449_; 
v___x_449_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_excludesZero(v_bound_444_);
v___y_440_ = v___x_449_;
goto v___jp_439_;
}
}
v___jp_439_:
{
if (v___y_440_ == 0)
{
lean_dec(v_tail_438_);
return v___y_440_;
}
else
{
v_x_435_ = v_tail_438_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1___boxed(lean_object* v_c_450_, lean_object* v_x_451_){
_start:
{
uint8_t v_res_452_; lean_object* v_r_453_; 
v_res_452_ = lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1(v_c_450_, v_x_451_);
lean_dec_ref(v_c_450_);
v_r_453_ = lean_box(v_res_452_);
return v_r_453_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0(lean_object* v_x_454_){
_start:
{
if (lean_obj_tag(v_x_454_) == 0)
{
uint8_t v___x_455_; 
v___x_455_ = 1;
return v___x_455_;
}
else
{
lean_object* v_head_456_; lean_object* v_tail_457_; uint8_t v___x_458_; 
v_head_456_ = lean_ctor_get(v_x_454_, 0);
lean_inc(v_head_456_);
v_tail_457_ = lean_ctor_get(v_x_454_, 1);
lean_inc(v_tail_457_);
lean_dec_ref_known(v_x_454_, 2);
v___x_458_ = lp_TensorEngine_TensorEngine_Coefficients_Interval_nonempty(v_head_456_);
if (v___x_458_ == 0)
{
lean_dec(v_tail_457_);
return v___x_458_;
}
else
{
v_x_454_ = v_tail_457_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0___boxed(lean_object* v_x_460_){
_start:
{
uint8_t v_res_461_; lean_object* v_r_462_; 
v_res_461_ = lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0(v_x_460_);
v_r_462_ = lean_box(v_res_461_);
return v_r_462_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Coefficients_check(lean_object* v_c_463_){
_start:
{
lean_object* v_box_464_; lean_object* v_coefs_465_; uint8_t v___x_466_; 
v_box_464_ = lean_ctor_get(v_c_463_, 1);
v_coefs_465_ = lean_ctor_get(v_c_463_, 2);
lean_inc(v_coefs_465_);
lean_inc(v_box_464_);
v___x_466_ = lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__0(v_box_464_);
if (v___x_466_ == 0)
{
lean_dec(v_coefs_465_);
lean_dec_ref(v_c_463_);
return v___x_466_;
}
else
{
uint8_t v___x_467_; 
v___x_467_ = lp_TensorEngine_List_all___at___00TensorEngine_Coefficients_check_spec__1(v_c_463_, v_coefs_465_);
lean_dec_ref(v_c_463_);
return v___x_467_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_check___boxed(lean_object* v_c_468_){
_start:
{
uint8_t v_res_469_; lean_object* v_r_470_; 
v_res_469_ = lp_TensorEngine_TensorEngine_Coefficients_check(v_c_468_);
v_r_470_ = lean_box(v_res_469_);
return v_r_470_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_CdfCheck(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_CdfCheck(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_Check(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Coefficients_piInterval = _init_lp_TensorEngine_TensorEngine_Coefficients_piInterval();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_piInterval);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
