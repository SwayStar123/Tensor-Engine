// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.Layout
// Imports: public import Init public meta import Init public import Mathlib.Data.Fin.Basic public import Mathlib.Tactic.Ring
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_K(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_K___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg(lean_object* v_x_1_){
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
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
case 5:
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
case 6:
{
lean_object* v___x_8_; 
v___x_8_ = lean_unsigned_to_nat(6u);
return v___x_8_;
}
case 7:
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
case 8:
{
lean_object* v___x_10_; 
v___x_10_ = lean_unsigned_to_nat(8u);
return v___x_10_;
}
default: 
{
lean_object* v___x_11_; 
v___x_11_ = lean_unsigned_to_nat(9u);
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg___boxed(lean_object* v_x_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg(v_x_12_);
lean_dec(v_x_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx(lean_object* v_S_14_, lean_object* v_d_15_, lean_object* v_x_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___redArg(v_x_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx___boxed(lean_object* v_S_18_, lean_object* v_d_19_, lean_object* v_x_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorIdx(v_S_18_, v_d_19_, v_x_20_);
lean_dec(v_x_20_);
lean_dec(v_d_19_);
lean_dec(v_S_18_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(lean_object* v_t_22_, lean_object* v_k_23_){
_start:
{
switch(lean_obj_tag(v_t_22_))
{
case 1:
{
return v_k_23_;
}
case 2:
{
lean_object* v_00_u03bc_24_; lean_object* v_p_25_; lean_object* v___x_26_; 
v_00_u03bc_24_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_00_u03bc_24_);
v_p_25_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_p_25_);
lean_dec_ref_known(v_t_22_, 2);
v___x_26_ = lean_apply_2(v_k_23_, v_00_u03bc_24_, v_p_25_);
return v___x_26_;
}
case 3:
{
lean_object* v_00_u03bc_27_; lean_object* v_t_28_; lean_object* v_p_29_; lean_object* v___x_30_; 
v_00_u03bc_27_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_00_u03bc_27_);
v_t_28_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_t_28_);
v_p_29_ = lean_ctor_get(v_t_22_, 2);
lean_inc(v_p_29_);
lean_dec_ref_known(v_t_22_, 3);
v___x_30_ = lean_apply_3(v_k_23_, v_00_u03bc_27_, v_t_28_, v_p_29_);
return v___x_30_;
}
case 4:
{
lean_object* v_t_31_; lean_object* v_p_32_; lean_object* v_q_33_; lean_object* v___x_34_; 
v_t_31_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_t_31_);
v_p_32_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_p_32_);
v_q_33_ = lean_ctor_get(v_t_22_, 2);
lean_inc(v_q_33_);
lean_dec_ref_known(v_t_22_, 3);
v___x_34_ = lean_apply_3(v_k_23_, v_t_31_, v_p_32_, v_q_33_);
return v___x_34_;
}
case 5:
{
lean_object* v_t_35_; lean_object* v_p_36_; lean_object* v___x_37_; 
v_t_35_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_t_35_);
v_p_36_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_p_36_);
lean_dec_ref_known(v_t_22_, 2);
v___x_37_ = lean_apply_2(v_k_23_, v_t_35_, v_p_36_);
return v___x_37_;
}
case 6:
{
lean_object* v_t_38_; lean_object* v_p_39_; lean_object* v___x_40_; 
v_t_38_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_t_38_);
v_p_39_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_p_39_);
lean_dec_ref_known(v_t_22_, 2);
v___x_40_ = lean_apply_2(v_k_23_, v_t_38_, v_p_39_);
return v___x_40_;
}
case 9:
{
lean_object* v_t_41_; lean_object* v_p_42_; lean_object* v_q_43_; lean_object* v___x_44_; 
v_t_41_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_t_41_);
v_p_42_ = lean_ctor_get(v_t_22_, 1);
lean_inc(v_p_42_);
v_q_43_ = lean_ctor_get(v_t_22_, 2);
lean_inc(v_q_43_);
lean_dec_ref_known(v_t_22_, 3);
v___x_44_ = lean_apply_3(v_k_23_, v_t_41_, v_p_42_, v_q_43_);
return v___x_44_;
}
default: 
{
lean_object* v_c_45_; lean_object* v___x_46_; 
v_c_45_ = lean_ctor_get(v_t_22_, 0);
lean_inc(v_c_45_);
lean_dec(v_t_22_);
v___x_46_ = lean_apply_1(v_k_23_, v_c_45_);
return v___x_46_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim(lean_object* v_S_47_, lean_object* v_d_48_, lean_object* v_motive_49_, lean_object* v_ctorIdx_50_, lean_object* v_t_51_, lean_object* v_h_52_, lean_object* v_k_53_){
_start:
{
lean_object* v___x_54_; 
v___x_54_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_51_, v_k_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___boxed(lean_object* v_S_55_, lean_object* v_d_56_, lean_object* v_motive_57_, lean_object* v_ctorIdx_58_, lean_object* v_t_59_, lean_object* v_h_60_, lean_object* v_k_61_){
_start:
{
lean_object* v_res_62_; 
v_res_62_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim(v_S_55_, v_d_56_, v_motive_57_, v_ctorIdx_58_, v_t_59_, v_h_60_, v_k_61_);
lean_dec(v_ctorIdx_58_);
lean_dec(v_d_56_);
lean_dec(v_S_55_);
return v_res_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim___redArg(lean_object* v_t_63_, lean_object* v_emb_64_){
_start:
{
lean_object* v___x_65_; 
v___x_65_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_63_, v_emb_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim(lean_object* v_S_66_, lean_object* v_d_67_, lean_object* v_motive_68_, lean_object* v_t_69_, lean_object* v_h_70_, lean_object* v_emb_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_69_, v_emb_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim___boxed(lean_object* v_S_73_, lean_object* v_d_74_, lean_object* v_motive_75_, lean_object* v_t_76_, lean_object* v_h_77_, lean_object* v_emb_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_emb_elim(v_S_73_, v_d_74_, v_motive_75_, v_t_76_, v_h_77_, v_emb_78_);
lean_dec(v_d_74_);
lean_dec(v_S_73_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim___redArg(lean_object* v_t_80_, lean_object* v_rd_81_){
_start:
{
lean_object* v___x_82_; 
v___x_82_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_80_, v_rd_81_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim(lean_object* v_S_83_, lean_object* v_d_84_, lean_object* v_motive_85_, lean_object* v_t_86_, lean_object* v_h_87_, lean_object* v_rd_88_){
_start:
{
lean_object* v___x_89_; 
v___x_89_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_86_, v_rd_88_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim___boxed(lean_object* v_S_90_, lean_object* v_d_91_, lean_object* v_motive_92_, lean_object* v_t_93_, lean_object* v_h_94_, lean_object* v_rd_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_rd_elim(v_S_90_, v_d_91_, v_motive_92_, v_t_93_, v_h_94_, v_rd_95_);
lean_dec(v_d_91_);
lean_dec(v_S_90_);
return v_res_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim___redArg(lean_object* v_t_97_, lean_object* v_fw_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_97_, v_fw_98_);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim(lean_object* v_S_100_, lean_object* v_d_101_, lean_object* v_motive_102_, lean_object* v_t_103_, lean_object* v_h_104_, lean_object* v_fw_105_){
_start:
{
lean_object* v___x_106_; 
v___x_106_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_103_, v_fw_105_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim___boxed(lean_object* v_S_107_, lean_object* v_d_108_, lean_object* v_motive_109_, lean_object* v_t_110_, lean_object* v_h_111_, lean_object* v_fw_112_){
_start:
{
lean_object* v_res_113_; 
v_res_113_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fw_elim(v_S_107_, v_d_108_, v_motive_109_, v_t_110_, v_h_111_, v_fw_112_);
lean_dec(v_d_108_);
lean_dec(v_S_107_);
return v_res_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim___redArg(lean_object* v_t_114_, lean_object* v_zf_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_114_, v_zf_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim(lean_object* v_S_117_, lean_object* v_d_118_, lean_object* v_motive_119_, lean_object* v_t_120_, lean_object* v_h_121_, lean_object* v_zf_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_120_, v_zf_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim___boxed(lean_object* v_S_124_, lean_object* v_d_125_, lean_object* v_motive_126_, lean_object* v_t_127_, lean_object* v_h_128_, lean_object* v_zf_129_){
_start:
{
lean_object* v_res_130_; 
v_res_130_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_zf_elim(v_S_124_, v_d_125_, v_motive_126_, v_t_127_, v_h_128_, v_zf_129_);
lean_dec(v_d_125_);
lean_dec(v_S_124_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim___redArg(lean_object* v_t_131_, lean_object* v_sc_132_){
_start:
{
lean_object* v___x_133_; 
v___x_133_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_131_, v_sc_132_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim(lean_object* v_S_134_, lean_object* v_d_135_, lean_object* v_motive_136_, lean_object* v_t_137_, lean_object* v_h_138_, lean_object* v_sc_139_){
_start:
{
lean_object* v___x_140_; 
v___x_140_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_137_, v_sc_139_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim___boxed(lean_object* v_S_141_, lean_object* v_d_142_, lean_object* v_motive_143_, lean_object* v_t_144_, lean_object* v_h_145_, lean_object* v_sc_146_){
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_sc_elim(v_S_141_, v_d_142_, v_motive_143_, v_t_144_, v_h_145_, v_sc_146_);
lean_dec(v_d_142_);
lean_dec(v_S_141_);
return v_res_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim___redArg(lean_object* v_t_148_, lean_object* v_fo_149_){
_start:
{
lean_object* v___x_150_; 
v___x_150_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_148_, v_fo_149_);
return v___x_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim(lean_object* v_S_151_, lean_object* v_d_152_, lean_object* v_motive_153_, lean_object* v_t_154_, lean_object* v_h_155_, lean_object* v_fo_156_){
_start:
{
lean_object* v___x_157_; 
v___x_157_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_154_, v_fo_156_);
return v___x_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim___boxed(lean_object* v_S_158_, lean_object* v_d_159_, lean_object* v_motive_160_, lean_object* v_t_161_, lean_object* v_h_162_, lean_object* v_fo_163_){
_start:
{
lean_object* v_res_164_; 
v_res_164_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fo_elim(v_S_158_, v_d_159_, v_motive_160_, v_t_161_, v_h_162_, v_fo_163_);
lean_dec(v_d_159_);
lean_dec(v_S_158_);
return v_res_164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim___redArg(lean_object* v_t_165_, lean_object* v_fm_166_){
_start:
{
lean_object* v___x_167_; 
v___x_167_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_165_, v_fm_166_);
return v___x_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim(lean_object* v_S_168_, lean_object* v_d_169_, lean_object* v_motive_170_, lean_object* v_t_171_, lean_object* v_h_172_, lean_object* v_fm_173_){
_start:
{
lean_object* v___x_174_; 
v___x_174_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_171_, v_fm_173_);
return v___x_174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim___boxed(lean_object* v_S_175_, lean_object* v_d_176_, lean_object* v_motive_177_, lean_object* v_t_178_, lean_object* v_h_179_, lean_object* v_fm_180_){
_start:
{
lean_object* v_res_181_; 
v_res_181_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_fm_elim(v_S_175_, v_d_176_, v_motive_177_, v_t_178_, v_h_179_, v_fm_180_);
lean_dec(v_d_176_);
lean_dec(v_S_175_);
return v_res_181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim___redArg(lean_object* v_t_182_, lean_object* v_bo_183_){
_start:
{
lean_object* v___x_184_; 
v___x_184_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_182_, v_bo_183_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim(lean_object* v_S_185_, lean_object* v_d_186_, lean_object* v_motive_187_, lean_object* v_t_188_, lean_object* v_h_189_, lean_object* v_bo_190_){
_start:
{
lean_object* v___x_191_; 
v___x_191_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_188_, v_bo_190_);
return v___x_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim___boxed(lean_object* v_S_192_, lean_object* v_d_193_, lean_object* v_motive_194_, lean_object* v_t_195_, lean_object* v_h_196_, lean_object* v_bo_197_){
_start:
{
lean_object* v_res_198_; 
v_res_198_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_bo_elim(v_S_192_, v_d_193_, v_motive_194_, v_t_195_, v_h_196_, v_bo_197_);
lean_dec(v_d_193_);
lean_dec(v_S_192_);
return v_res_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim___redArg(lean_object* v_t_199_, lean_object* v_za_200_){
_start:
{
lean_object* v___x_201_; 
v___x_201_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_199_, v_za_200_);
return v___x_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim(lean_object* v_S_202_, lean_object* v_d_203_, lean_object* v_motive_204_, lean_object* v_t_205_, lean_object* v_h_206_, lean_object* v_za_207_){
_start:
{
lean_object* v___x_208_; 
v___x_208_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_205_, v_za_207_);
return v___x_208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim___boxed(lean_object* v_S_209_, lean_object* v_d_210_, lean_object* v_motive_211_, lean_object* v_t_212_, lean_object* v_h_213_, lean_object* v_za_214_){
_start:
{
lean_object* v_res_215_; 
v_res_215_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_za_elim(v_S_209_, v_d_210_, v_motive_211_, v_t_212_, v_h_213_, v_za_214_);
lean_dec(v_d_210_);
lean_dec(v_S_209_);
return v_res_215_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim___redArg(lean_object* v_t_216_, lean_object* v_dp_217_){
_start:
{
lean_object* v___x_218_; 
v___x_218_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_216_, v_dp_217_);
return v___x_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim(lean_object* v_S_219_, lean_object* v_d_220_, lean_object* v_motive_221_, lean_object* v_t_222_, lean_object* v_h_223_, lean_object* v_dp_224_){
_start:
{
lean_object* v___x_225_; 
v___x_225_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_ctorElim___redArg(v_t_222_, v_dp_224_);
return v___x_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim___boxed(lean_object* v_S_226_, lean_object* v_d_227_, lean_object* v_motive_228_, lean_object* v_t_229_, lean_object* v_h_230_, lean_object* v_dp_231_){
_start:
{
lean_object* v_res_232_; 
v_res_232_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_dp_elim(v_S_226_, v_d_227_, v_motive_228_, v_t_229_, v_h_230_, v_dp_231_);
lean_dec(v_d_227_);
lean_dec(v_S_226_);
return v_res_232_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg(lean_object* v_x_233_){
_start:
{
switch(lean_obj_tag(v_x_233_))
{
case 2:
{
lean_object* v_00_u03bc_234_; lean_object* v___x_235_; lean_object* v___x_236_; 
v_00_u03bc_234_ = lean_ctor_get(v_x_233_, 0);
v___x_235_ = lean_unsigned_to_nat(1u);
v___x_236_ = lean_nat_add(v___x_235_, v_00_u03bc_234_);
return v___x_236_;
}
case 3:
{
lean_object* v_00_u03bc_237_; lean_object* v_t_238_; lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; 
v_00_u03bc_237_ = lean_ctor_get(v_x_233_, 0);
v_t_238_ = lean_ctor_get(v_x_233_, 1);
v___x_239_ = lean_unsigned_to_nat(4u);
v___x_240_ = lean_unsigned_to_nat(10u);
v___x_241_ = lean_nat_mul(v___x_240_, v_t_238_);
v___x_242_ = lean_nat_add(v___x_239_, v___x_241_);
lean_dec(v___x_241_);
v___x_243_ = lean_nat_add(v___x_242_, v_00_u03bc_237_);
lean_dec(v___x_242_);
v___x_244_ = lean_unsigned_to_nat(2u);
v___x_245_ = lean_unsigned_to_nat(3u);
v___x_246_ = lean_nat_div(v_00_u03bc_237_, v___x_245_);
v___x_247_ = lean_nat_mul(v___x_244_, v___x_246_);
lean_dec(v___x_246_);
v___x_248_ = lean_nat_add(v___x_243_, v___x_247_);
lean_dec(v___x_247_);
lean_dec(v___x_243_);
return v___x_248_;
}
case 4:
{
lean_object* v_t_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; 
v_t_249_ = lean_ctor_get(v_x_233_, 0);
v___x_250_ = lean_unsigned_to_nat(7u);
v___x_251_ = lean_unsigned_to_nat(10u);
v___x_252_ = lean_nat_mul(v___x_251_, v_t_249_);
v___x_253_ = lean_nat_add(v___x_250_, v___x_252_);
lean_dec(v___x_252_);
return v___x_253_;
}
case 5:
{
lean_object* v_t_254_; lean_object* v___x_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; 
v_t_254_ = lean_ctor_get(v_x_233_, 0);
v___x_255_ = lean_unsigned_to_nat(8u);
v___x_256_ = lean_unsigned_to_nat(10u);
v___x_257_ = lean_nat_mul(v___x_256_, v_t_254_);
v___x_258_ = lean_nat_add(v___x_255_, v___x_257_);
lean_dec(v___x_257_);
return v___x_258_;
}
case 6:
{
lean_object* v_t_259_; lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; 
v_t_259_ = lean_ctor_get(v_x_233_, 0);
v___x_260_ = lean_unsigned_to_nat(10u);
v___x_261_ = lean_nat_mul(v___x_260_, v_t_259_);
v___x_262_ = lean_nat_add(v___x_260_, v___x_261_);
lean_dec(v___x_261_);
return v___x_262_;
}
case 7:
{
lean_object* v_t_263_; lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v_t_263_ = lean_ctor_get(v_x_233_, 0);
v___x_264_ = lean_unsigned_to_nat(11u);
v___x_265_ = lean_unsigned_to_nat(10u);
v___x_266_ = lean_nat_mul(v___x_265_, v_t_263_);
v___x_267_ = lean_nat_add(v___x_264_, v___x_266_);
lean_dec(v___x_266_);
return v___x_267_;
}
case 8:
{
lean_object* v_t_268_; lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; 
v_t_268_ = lean_ctor_get(v_x_233_, 0);
v___x_269_ = lean_unsigned_to_nat(12u);
v___x_270_ = lean_unsigned_to_nat(10u);
v___x_271_ = lean_nat_mul(v___x_270_, v_t_268_);
v___x_272_ = lean_nat_add(v___x_269_, v___x_271_);
lean_dec(v___x_271_);
return v___x_272_;
}
case 9:
{
lean_object* v_t_273_; lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; 
v_t_273_ = lean_ctor_get(v_x_233_, 0);
v___x_274_ = lean_unsigned_to_nat(13u);
v___x_275_ = lean_unsigned_to_nat(10u);
v___x_276_ = lean_nat_mul(v___x_275_, v_t_273_);
v___x_277_ = lean_nat_add(v___x_274_, v___x_276_);
lean_dec(v___x_276_);
return v___x_277_;
}
default: 
{
lean_object* v___x_278_; 
v___x_278_ = lean_unsigned_to_nat(0u);
return v___x_278_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg___boxed(lean_object* v_x_279_){
_start:
{
lean_object* v_res_280_; 
v_res_280_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg(v_x_279_);
lean_dec(v_x_279_);
return v_res_280_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major(lean_object* v_S_281_, lean_object* v_d_282_, lean_object* v_x_283_){
_start:
{
lean_object* v___x_284_; 
v___x_284_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg(v_x_283_);
return v___x_284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___boxed(lean_object* v_S_285_, lean_object* v_d_286_, lean_object* v_x_287_){
_start:
{
lean_object* v_res_288_; 
v_res_288_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major(v_S_285_, v_d_286_, v_x_287_);
lean_dec(v_x_287_);
lean_dec(v_d_286_);
lean_dec(v_S_285_);
return v_res_288_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor(lean_object* v_S_289_, lean_object* v_d_290_, lean_object* v_x_291_){
_start:
{
lean_object* v_p_293_; lean_object* v_q_294_; 
switch(lean_obj_tag(v_x_291_))
{
case 0:
{
lean_object* v_c_297_; 
v_c_297_ = lean_ctor_get(v_x_291_, 0);
lean_inc(v_c_297_);
return v_c_297_;
}
case 1:
{
lean_inc(v_d_290_);
return v_d_290_;
}
case 2:
{
lean_object* v_p_298_; 
v_p_298_ = lean_ctor_get(v_x_291_, 1);
lean_inc(v_p_298_);
return v_p_298_;
}
case 3:
{
lean_object* v_p_299_; 
v_p_299_ = lean_ctor_get(v_x_291_, 2);
lean_inc(v_p_299_);
return v_p_299_;
}
case 4:
{
lean_object* v_p_300_; lean_object* v_q_301_; 
v_p_300_ = lean_ctor_get(v_x_291_, 1);
v_q_301_ = lean_ctor_get(v_x_291_, 2);
v_p_293_ = v_p_300_;
v_q_294_ = v_q_301_;
goto v___jp_292_;
}
case 5:
{
lean_object* v_p_302_; 
v_p_302_ = lean_ctor_get(v_x_291_, 1);
lean_inc(v_p_302_);
return v_p_302_;
}
case 6:
{
lean_object* v_p_303_; 
v_p_303_ = lean_ctor_get(v_x_291_, 1);
lean_inc(v_p_303_);
return v_p_303_;
}
case 9:
{
lean_object* v_p_304_; lean_object* v_q_305_; 
v_p_304_ = lean_ctor_get(v_x_291_, 1);
v_q_305_ = lean_ctor_get(v_x_291_, 2);
v_p_293_ = v_p_304_;
v_q_294_ = v_q_305_;
goto v___jp_292_;
}
default: 
{
lean_object* v___x_306_; 
v___x_306_ = lean_unsigned_to_nat(0u);
return v___x_306_;
}
}
v___jp_292_:
{
lean_object* v___x_295_; lean_object* v___x_296_; 
v___x_295_ = lean_nat_mul(v_p_293_, v_S_289_);
v___x_296_ = lean_nat_add(v___x_295_, v_q_294_);
lean_dec(v___x_295_);
return v___x_296_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor___boxed(lean_object* v_S_307_, lean_object* v_d_308_, lean_object* v_x_309_){
_start:
{
lean_object* v_res_310_; 
v_res_310_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor(v_S_307_, v_d_308_, v_x_309_);
lean_dec(v_x_309_);
lean_dec(v_d_308_);
lean_dec(v_S_307_);
return v_res_310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R(lean_object* v_S_311_, lean_object* v_d_312_){
_start:
{
lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; 
v___x_313_ = lean_nat_mul(v_S_311_, v_S_311_);
v___x_314_ = lean_nat_add(v___x_313_, v_d_312_);
lean_dec(v___x_313_);
v___x_315_ = lean_unsigned_to_nat(1u);
v___x_316_ = lean_nat_add(v___x_314_, v___x_315_);
lean_dec(v___x_314_);
return v___x_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R___boxed(lean_object* v_S_317_, lean_object* v_d_318_){
_start:
{
lean_object* v_res_319_; 
v_res_319_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R(v_S_317_, v_d_318_);
lean_dec(v_d_318_);
lean_dec(v_S_317_);
return v_res_319_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base(lean_object* v_S_320_, lean_object* v_d_321_, lean_object* v_m_322_){
_start:
{
lean_object* v___x_323_; lean_object* v___x_324_; 
v___x_323_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_R(v_S_320_, v_d_321_);
v___x_324_ = lean_nat_mul(v_m_322_, v___x_323_);
lean_dec(v___x_323_);
return v___x_324_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base___boxed(lean_object* v_S_325_, lean_object* v_d_326_, lean_object* v_m_327_){
_start:
{
lean_object* v_res_328_; 
v_res_328_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base(v_S_325_, v_d_326_, v_m_327_);
lean_dec(v_m_327_);
lean_dec(v_d_326_);
lean_dec(v_S_325_);
return v_res_328_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(lean_object* v_S_329_, lean_object* v_d_330_, lean_object* v_s_331_){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___x_335_; 
v___x_332_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_major___redArg(v_s_331_);
v___x_333_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base(v_S_329_, v_d_330_, v___x_332_);
lean_dec(v___x_332_);
v___x_334_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Slot_minor(v_S_329_, v_d_330_, v_s_331_);
v___x_335_ = lean_nat_add(v___x_333_, v___x_334_);
lean_dec(v___x_334_);
lean_dec(v___x_333_);
return v___x_335_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx___boxed(lean_object* v_S_336_, lean_object* v_d_337_, lean_object* v_s_338_){
_start:
{
lean_object* v_res_339_; 
v_res_339_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_336_, v_d_337_, v_s_338_);
lean_dec(v_s_338_);
lean_dec(v_d_337_);
lean_dec(v_S_336_);
return v_res_339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_K(lean_object* v_S_340_, lean_object* v_d_341_, lean_object* v_T_342_){
_start:
{
lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; 
v___x_343_ = lean_unsigned_to_nat(11u);
v___x_344_ = lean_unsigned_to_nat(10u);
v___x_345_ = lean_nat_mul(v___x_344_, v_T_342_);
v___x_346_ = lean_nat_add(v___x_343_, v___x_345_);
lean_dec(v___x_345_);
v___x_347_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_base(v_S_340_, v_d_341_, v___x_346_);
lean_dec(v___x_346_);
return v___x_347_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_K___boxed(lean_object* v_S_348_, lean_object* v_d_349_, lean_object* v_T_350_){
_start:
{
lean_object* v_res_351_; 
v_res_351_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_K(v_S_348_, v_d_349_, v_T_350_);
lean_dec(v_T_350_);
lean_dec(v_d_349_);
lean_dec(v_S_348_);
return v_res_351_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter___redArg(lean_object* v_x_352_, lean_object* v_h__1_353_, lean_object* v_h__2_354_, lean_object* v_h__3_355_, lean_object* v_h__4_356_, lean_object* v_h__5_357_, lean_object* v_h__6_358_, lean_object* v_h__7_359_, lean_object* v_h__8_360_, lean_object* v_h__9_361_, lean_object* v_h__10_362_){
_start:
{
switch(lean_obj_tag(v_x_352_))
{
case 0:
{
lean_object* v_c_363_; lean_object* v___x_364_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
v_c_363_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_c_363_);
lean_dec_ref_known(v_x_352_, 1);
v___x_364_ = lean_apply_1(v_h__1_353_, v_c_363_);
return v___x_364_;
}
case 1:
{
lean_object* v___x_365_; lean_object* v___x_366_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__1_353_);
v___x_365_ = lean_box(0);
v___x_366_ = lean_apply_1(v_h__2_354_, v___x_365_);
return v___x_366_;
}
case 2:
{
lean_object* v_00_u03bc_367_; lean_object* v_p_368_; lean_object* v___x_369_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_00_u03bc_367_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_00_u03bc_367_);
v_p_368_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_p_368_);
lean_dec_ref_known(v_x_352_, 2);
v___x_369_ = lean_apply_2(v_h__3_355_, v_00_u03bc_367_, v_p_368_);
return v___x_369_;
}
case 3:
{
lean_object* v_00_u03bc_370_; lean_object* v_t_371_; lean_object* v_p_372_; lean_object* v___x_373_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_00_u03bc_370_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_00_u03bc_370_);
v_t_371_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_t_371_);
v_p_372_ = lean_ctor_get(v_x_352_, 2);
lean_inc(v_p_372_);
lean_dec_ref_known(v_x_352_, 3);
v___x_373_ = lean_apply_3(v_h__4_356_, v_00_u03bc_370_, v_t_371_, v_p_372_);
return v___x_373_;
}
case 4:
{
lean_object* v_t_374_; lean_object* v_p_375_; lean_object* v_q_376_; lean_object* v___x_377_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_374_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_374_);
v_p_375_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_p_375_);
v_q_376_ = lean_ctor_get(v_x_352_, 2);
lean_inc(v_q_376_);
lean_dec_ref_known(v_x_352_, 3);
v___x_377_ = lean_apply_3(v_h__5_357_, v_t_374_, v_p_375_, v_q_376_);
return v___x_377_;
}
case 5:
{
lean_object* v_t_378_; lean_object* v_p_379_; lean_object* v___x_380_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_378_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_378_);
v_p_379_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_p_379_);
lean_dec_ref_known(v_x_352_, 2);
v___x_380_ = lean_apply_2(v_h__6_358_, v_t_378_, v_p_379_);
return v___x_380_;
}
case 6:
{
lean_object* v_t_381_; lean_object* v_p_382_; lean_object* v___x_383_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_381_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_381_);
v_p_382_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_p_382_);
lean_dec_ref_known(v_x_352_, 2);
v___x_383_ = lean_apply_2(v_h__7_359_, v_t_381_, v_p_382_);
return v___x_383_;
}
case 7:
{
lean_object* v_t_384_; lean_object* v___x_385_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__9_361_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_384_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_384_);
lean_dec_ref_known(v_x_352_, 1);
v___x_385_ = lean_apply_1(v_h__8_360_, v_t_384_);
return v___x_385_;
}
case 8:
{
lean_object* v_t_386_; lean_object* v___x_387_; 
lean_dec(v_h__10_362_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_386_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_386_);
lean_dec_ref_known(v_x_352_, 1);
v___x_387_ = lean_apply_1(v_h__9_361_, v_t_386_);
return v___x_387_;
}
default: 
{
lean_object* v_t_388_; lean_object* v_p_389_; lean_object* v_q_390_; lean_object* v___x_391_; 
lean_dec(v_h__9_361_);
lean_dec(v_h__8_360_);
lean_dec(v_h__7_359_);
lean_dec(v_h__6_358_);
lean_dec(v_h__5_357_);
lean_dec(v_h__4_356_);
lean_dec(v_h__3_355_);
lean_dec(v_h__2_354_);
lean_dec(v_h__1_353_);
v_t_388_ = lean_ctor_get(v_x_352_, 0);
lean_inc(v_t_388_);
v_p_389_ = lean_ctor_get(v_x_352_, 1);
lean_inc(v_p_389_);
v_q_390_ = lean_ctor_get(v_x_352_, 2);
lean_inc(v_q_390_);
lean_dec_ref_known(v_x_352_, 3);
v___x_391_ = lean_apply_3(v_h__10_362_, v_t_388_, v_p_389_, v_q_390_);
return v___x_391_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter(lean_object* v_S_392_, lean_object* v_d_393_, lean_object* v_motive_394_, lean_object* v_x_395_, lean_object* v_h__1_396_, lean_object* v_h__2_397_, lean_object* v_h__3_398_, lean_object* v_h__4_399_, lean_object* v_h__5_400_, lean_object* v_h__6_401_, lean_object* v_h__7_402_, lean_object* v_h__8_403_, lean_object* v_h__9_404_, lean_object* v_h__10_405_){
_start:
{
switch(lean_obj_tag(v_x_395_))
{
case 0:
{
lean_object* v_c_406_; lean_object* v___x_407_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
v_c_406_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_c_406_);
lean_dec_ref_known(v_x_395_, 1);
v___x_407_ = lean_apply_1(v_h__1_396_, v_c_406_);
return v___x_407_;
}
case 1:
{
lean_object* v___x_408_; lean_object* v___x_409_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__1_396_);
v___x_408_ = lean_box(0);
v___x_409_ = lean_apply_1(v_h__2_397_, v___x_408_);
return v___x_409_;
}
case 2:
{
lean_object* v_00_u03bc_410_; lean_object* v_p_411_; lean_object* v___x_412_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_00_u03bc_410_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_00_u03bc_410_);
v_p_411_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_p_411_);
lean_dec_ref_known(v_x_395_, 2);
v___x_412_ = lean_apply_2(v_h__3_398_, v_00_u03bc_410_, v_p_411_);
return v___x_412_;
}
case 3:
{
lean_object* v_00_u03bc_413_; lean_object* v_t_414_; lean_object* v_p_415_; lean_object* v___x_416_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_00_u03bc_413_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_00_u03bc_413_);
v_t_414_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_t_414_);
v_p_415_ = lean_ctor_get(v_x_395_, 2);
lean_inc(v_p_415_);
lean_dec_ref_known(v_x_395_, 3);
v___x_416_ = lean_apply_3(v_h__4_399_, v_00_u03bc_413_, v_t_414_, v_p_415_);
return v___x_416_;
}
case 4:
{
lean_object* v_t_417_; lean_object* v_p_418_; lean_object* v_q_419_; lean_object* v___x_420_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_417_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_417_);
v_p_418_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_p_418_);
v_q_419_ = lean_ctor_get(v_x_395_, 2);
lean_inc(v_q_419_);
lean_dec_ref_known(v_x_395_, 3);
v___x_420_ = lean_apply_3(v_h__5_400_, v_t_417_, v_p_418_, v_q_419_);
return v___x_420_;
}
case 5:
{
lean_object* v_t_421_; lean_object* v_p_422_; lean_object* v___x_423_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_421_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_421_);
v_p_422_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_p_422_);
lean_dec_ref_known(v_x_395_, 2);
v___x_423_ = lean_apply_2(v_h__6_401_, v_t_421_, v_p_422_);
return v___x_423_;
}
case 6:
{
lean_object* v_t_424_; lean_object* v_p_425_; lean_object* v___x_426_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_424_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_424_);
v_p_425_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_p_425_);
lean_dec_ref_known(v_x_395_, 2);
v___x_426_ = lean_apply_2(v_h__7_402_, v_t_424_, v_p_425_);
return v___x_426_;
}
case 7:
{
lean_object* v_t_427_; lean_object* v___x_428_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__9_404_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_427_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_427_);
lean_dec_ref_known(v_x_395_, 1);
v___x_428_ = lean_apply_1(v_h__8_403_, v_t_427_);
return v___x_428_;
}
case 8:
{
lean_object* v_t_429_; lean_object* v___x_430_; 
lean_dec(v_h__10_405_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_429_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_429_);
lean_dec_ref_known(v_x_395_, 1);
v___x_430_ = lean_apply_1(v_h__9_404_, v_t_429_);
return v___x_430_;
}
default: 
{
lean_object* v_t_431_; lean_object* v_p_432_; lean_object* v_q_433_; lean_object* v___x_434_; 
lean_dec(v_h__9_404_);
lean_dec(v_h__8_403_);
lean_dec(v_h__7_402_);
lean_dec(v_h__6_401_);
lean_dec(v_h__5_400_);
lean_dec(v_h__4_399_);
lean_dec(v_h__3_398_);
lean_dec(v_h__2_397_);
lean_dec(v_h__1_396_);
v_t_431_ = lean_ctor_get(v_x_395_, 0);
lean_inc(v_t_431_);
v_p_432_ = lean_ctor_get(v_x_395_, 1);
lean_inc(v_p_432_);
v_q_433_ = lean_ctor_get(v_x_395_, 2);
lean_inc(v_q_433_);
lean_dec_ref_known(v_x_395_, 3);
v___x_434_ = lean_apply_3(v_h__10_405_, v_t_431_, v_p_432_, v_q_433_);
return v___x_434_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter___boxed(lean_object* v_S_435_, lean_object* v_d_436_, lean_object* v_motive_437_, lean_object* v_x_438_, lean_object* v_h__1_439_, lean_object* v_h__2_440_, lean_object* v_h__3_441_, lean_object* v_h__4_442_, lean_object* v_h__5_443_, lean_object* v_h__6_444_, lean_object* v_h__7_445_, lean_object* v_h__8_446_, lean_object* v_h__9_447_, lean_object* v_h__10_448_){
_start:
{
lean_object* v_res_449_; 
v_res_449_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Layout_0__TensorEngine_Programs_AttentionAdam_Prog_Slot_major_match__1_splitter(v_S_435_, v_d_436_, v_motive_437_, v_x_438_, v_h__1_439_, v_h__2_440_, v_h__3_441_, v_h__4_442_, v_h__5_443_, v_h__6_444_, v_h__7_445_, v_h__8_446_, v_h__9_447_, v_h__10_448_);
lean_dec(v_d_436_);
lean_dec(v_S_435_);
return v_res_449_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Fin_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Ring(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Layout(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Data_Fin_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Ring(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
