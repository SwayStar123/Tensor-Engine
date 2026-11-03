// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.MatrixInvariant public import TensorEngine.Proofs.AttentionLimit.LinProg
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
lean_object* l_id___boxed(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_row_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_row_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vpar_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vpar_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_cst_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_cst_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_sum_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_sum_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_scl_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_scl_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_lip_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_lip_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_bmul_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_bmul_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vmul_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vmul_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_fwd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_fwd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_bwd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_bwd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_row_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_row_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_mom_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_mom_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_RE_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_RE_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ev___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ev(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_id___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg(lean_object* v_x_1_){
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
default: 
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg___boxed(lean_object* v_x_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg(v_x_10_);
lean_dec_ref(v_x_10_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx(lean_object* v_Tag_12_, lean_object* v_Vec_13_, lean_object* v_x_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___redArg(v_x_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx___boxed(lean_object* v_Tag_16_, lean_object* v_Vec_17_, lean_object* v_x_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorIdx(v_Tag_16_, v_Vec_17_, v_x_18_);
lean_dec_ref(v_x_18_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(lean_object* v_t_20_, lean_object* v_k_21_){
_start:
{
switch(lean_obj_tag(v_t_20_))
{
case 3:
{
lean_object* v_k_22_; lean_object* v_es_23_; lean_object* v___x_24_; 
v_k_22_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_k_22_);
v_es_23_ = lean_ctor_get(v_t_20_, 1);
lean_inc_ref(v_es_23_);
lean_dec_ref_known(v_t_20_, 2);
v___x_24_ = lean_apply_2(v_k_21_, v_k_22_, v_es_23_);
return v___x_24_;
}
case 4:
{
lean_object* v_k_25_; lean_object* v_00_u03c3_26_; lean_object* v_ms_27_; lean_object* v_e_28_; lean_object* v___x_29_; 
v_k_25_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_k_25_);
v_00_u03c3_26_ = lean_ctor_get(v_t_20_, 1);
lean_inc(v_00_u03c3_26_);
v_ms_27_ = lean_ctor_get(v_t_20_, 2);
lean_inc(v_ms_27_);
v_e_28_ = lean_ctor_get(v_t_20_, 3);
lean_inc_ref(v_e_28_);
lean_dec_ref_known(v_t_20_, 4);
v___x_29_ = lean_apply_4(v_k_21_, v_k_25_, v_00_u03c3_26_, v_ms_27_, v_e_28_);
return v___x_29_;
}
case 5:
{
lean_object* v_g_30_; lean_object* v_e_31_; lean_object* v___x_32_; 
v_g_30_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_g_30_);
v_e_31_ = lean_ctor_get(v_t_20_, 1);
lean_inc_ref(v_e_31_);
lean_dec_ref_known(v_t_20_, 2);
v___x_32_ = lean_apply_2(v_k_21_, v_g_30_, v_e_31_);
return v___x_32_;
}
case 6:
{
lean_object* v_g_33_; lean_object* v_e_34_; lean_object* v_e_x27_35_; lean_object* v___x_36_; 
v_g_33_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_g_33_);
v_e_34_ = lean_ctor_get(v_t_20_, 1);
lean_inc_ref(v_e_34_);
v_e_x27_35_ = lean_ctor_get(v_t_20_, 2);
lean_inc_ref(v_e_x27_35_);
lean_dec_ref_known(v_t_20_, 3);
v___x_36_ = lean_apply_3(v_k_21_, v_g_33_, v_e_34_, v_e_x27_35_);
return v___x_36_;
}
case 7:
{
lean_object* v_v_37_; lean_object* v_e_38_; lean_object* v___x_39_; 
v_v_37_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_v_37_);
v_e_38_ = lean_ctor_get(v_t_20_, 1);
lean_inc_ref(v_e_38_);
lean_dec_ref_known(v_t_20_, 2);
v___x_39_ = lean_apply_2(v_k_21_, v_v_37_, v_e_38_);
return v___x_39_;
}
default: 
{
lean_object* v_a_40_; lean_object* v___x_41_; 
v_a_40_ = lean_ctor_get(v_t_20_, 0);
lean_inc(v_a_40_);
lean_dec_ref(v_t_20_);
v___x_41_ = lean_apply_1(v_k_21_, v_a_40_);
return v___x_41_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim(lean_object* v_Tag_42_, lean_object* v_Vec_43_, lean_object* v_motive_44_, lean_object* v_ctorIdx_45_, lean_object* v_t_46_, lean_object* v_h_47_, lean_object* v_k_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_46_, v_k_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___boxed(lean_object* v_Tag_50_, lean_object* v_Vec_51_, lean_object* v_motive_52_, lean_object* v_ctorIdx_53_, lean_object* v_t_54_, lean_object* v_h_55_, lean_object* v_k_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim(v_Tag_50_, v_Vec_51_, v_motive_52_, v_ctorIdx_53_, v_t_54_, v_h_55_, v_k_56_);
lean_dec(v_ctorIdx_53_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_row_elim___redArg(lean_object* v_t_58_, lean_object* v_row_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_58_, v_row_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_row_elim(lean_object* v_Tag_61_, lean_object* v_Vec_62_, lean_object* v_motive_63_, lean_object* v_t_64_, lean_object* v_h_65_, lean_object* v_row_66_){
_start:
{
lean_object* v___x_67_; 
v___x_67_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_64_, v_row_66_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vpar_elim___redArg(lean_object* v_t_68_, lean_object* v_vpar_69_){
_start:
{
lean_object* v___x_70_; 
v___x_70_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_68_, v_vpar_69_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vpar_elim(lean_object* v_Tag_71_, lean_object* v_Vec_72_, lean_object* v_motive_73_, lean_object* v_t_74_, lean_object* v_h_75_, lean_object* v_vpar_76_){
_start:
{
lean_object* v___x_77_; 
v___x_77_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_74_, v_vpar_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_cst_elim___redArg(lean_object* v_t_78_, lean_object* v_cst_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_78_, v_cst_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_cst_elim(lean_object* v_Tag_81_, lean_object* v_Vec_82_, lean_object* v_motive_83_, lean_object* v_t_84_, lean_object* v_h_85_, lean_object* v_cst_86_){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_84_, v_cst_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_sum_elim___redArg(lean_object* v_t_88_, lean_object* v_sum_89_){
_start:
{
lean_object* v___x_90_; 
v___x_90_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_88_, v_sum_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_sum_elim(lean_object* v_Tag_91_, lean_object* v_Vec_92_, lean_object* v_motive_93_, lean_object* v_t_94_, lean_object* v_h_95_, lean_object* v_sum_96_){
_start:
{
lean_object* v___x_97_; 
v___x_97_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_94_, v_sum_96_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_scl_elim___redArg(lean_object* v_t_98_, lean_object* v_scl_99_){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_98_, v_scl_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_scl_elim(lean_object* v_Tag_101_, lean_object* v_Vec_102_, lean_object* v_motive_103_, lean_object* v_t_104_, lean_object* v_h_105_, lean_object* v_scl_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_104_, v_scl_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_lip_elim___redArg(lean_object* v_t_108_, lean_object* v_lip_109_){
_start:
{
lean_object* v___x_110_; 
v___x_110_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_108_, v_lip_109_);
return v___x_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_lip_elim(lean_object* v_Tag_111_, lean_object* v_Vec_112_, lean_object* v_motive_113_, lean_object* v_t_114_, lean_object* v_h_115_, lean_object* v_lip_116_){
_start:
{
lean_object* v___x_117_; 
v___x_117_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_114_, v_lip_116_);
return v___x_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_bmul_elim___redArg(lean_object* v_t_118_, lean_object* v_bmul_119_){
_start:
{
lean_object* v___x_120_; 
v___x_120_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_118_, v_bmul_119_);
return v___x_120_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_bmul_elim(lean_object* v_Tag_121_, lean_object* v_Vec_122_, lean_object* v_motive_123_, lean_object* v_t_124_, lean_object* v_h_125_, lean_object* v_bmul_126_){
_start:
{
lean_object* v___x_127_; 
v___x_127_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_124_, v_bmul_126_);
return v___x_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vmul_elim___redArg(lean_object* v_t_128_, lean_object* v_vmul_129_){
_start:
{
lean_object* v___x_130_; 
v___x_130_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_128_, v_vmul_129_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_vmul_elim(lean_object* v_Tag_131_, lean_object* v_Vec_132_, lean_object* v_motive_133_, lean_object* v_t_134_, lean_object* v_h_135_, lean_object* v_vmul_136_){
_start:
{
lean_object* v___x_137_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_ctorElim___redArg(v_t_134_, v_vmul_136_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg(lean_object* v_x_138_){
_start:
{
switch(lean_obj_tag(v_x_138_))
{
case 0:
{
lean_object* v___x_139_; 
v___x_139_ = lean_unsigned_to_nat(0u);
return v___x_139_;
}
case 1:
{
lean_object* v___x_140_; 
v___x_140_ = lean_unsigned_to_nat(1u);
return v___x_140_;
}
case 2:
{
lean_object* v___x_141_; 
v___x_141_ = lean_unsigned_to_nat(2u);
return v___x_141_;
}
default: 
{
lean_object* v___x_142_; 
v___x_142_ = lean_unsigned_to_nat(3u);
return v___x_142_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg___boxed(lean_object* v_x_143_){
_start:
{
lean_object* v_res_144_; 
v_res_144_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg(v_x_143_);
lean_dec_ref(v_x_143_);
return v_res_144_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx(lean_object* v_Tag_145_, lean_object* v_Mat_146_, lean_object* v_Vec_147_, lean_object* v_x_148_){
_start:
{
lean_object* v___x_149_; 
v___x_149_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___redArg(v_x_148_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx___boxed(lean_object* v_Tag_150_, lean_object* v_Mat_151_, lean_object* v_Vec_152_, lean_object* v_x_153_){
_start:
{
lean_object* v_res_154_; 
v_res_154_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorIdx(v_Tag_150_, v_Mat_151_, v_Vec_152_, v_x_153_);
lean_dec_ref(v_x_153_);
return v_res_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(lean_object* v_t_155_, lean_object* v_k_156_){
_start:
{
switch(lean_obj_tag(v_t_155_))
{
case 2:
{
lean_object* v_e_157_; lean_object* v___x_158_; 
v_e_157_ = lean_ctor_get(v_t_155_, 0);
lean_inc_ref(v_e_157_);
lean_dec_ref_known(v_t_155_, 1);
v___x_158_ = lean_apply_1(v_k_156_, v_e_157_);
return v___x_158_;
}
case 3:
{
lean_object* v_e_159_; lean_object* v_e_x27_160_; lean_object* v___x_161_; 
v_e_159_ = lean_ctor_get(v_t_155_, 0);
lean_inc_ref(v_e_159_);
v_e_x27_160_ = lean_ctor_get(v_t_155_, 1);
lean_inc_ref(v_e_x27_160_);
lean_dec_ref_known(v_t_155_, 2);
v___x_161_ = lean_apply_2(v_k_156_, v_e_159_, v_e_x27_160_);
return v___x_161_;
}
default: 
{
lean_object* v_k_162_; lean_object* v_e_163_; lean_object* v___x_164_; 
v_k_162_ = lean_ctor_get(v_t_155_, 0);
lean_inc(v_k_162_);
v_e_163_ = lean_ctor_get(v_t_155_, 1);
lean_inc_ref(v_e_163_);
lean_dec_ref(v_t_155_);
v___x_164_ = lean_apply_2(v_k_156_, v_k_162_, v_e_163_);
return v___x_164_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim(lean_object* v_Tag_165_, lean_object* v_Mat_166_, lean_object* v_Vec_167_, lean_object* v_motive_168_, lean_object* v_ctorIdx_169_, lean_object* v_t_170_, lean_object* v_h_171_, lean_object* v_k_172_){
_start:
{
lean_object* v___x_173_; 
v___x_173_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_170_, v_k_172_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___boxed(lean_object* v_Tag_174_, lean_object* v_Mat_175_, lean_object* v_Vec_176_, lean_object* v_motive_177_, lean_object* v_ctorIdx_178_, lean_object* v_t_179_, lean_object* v_h_180_, lean_object* v_k_181_){
_start:
{
lean_object* v_res_182_; 
v_res_182_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim(v_Tag_174_, v_Mat_175_, v_Vec_176_, v_motive_177_, v_ctorIdx_178_, v_t_179_, v_h_180_, v_k_181_);
lean_dec(v_ctorIdx_178_);
return v_res_182_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_fwd_elim___redArg(lean_object* v_t_183_, lean_object* v_fwd_184_){
_start:
{
lean_object* v___x_185_; 
v___x_185_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_183_, v_fwd_184_);
return v___x_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_fwd_elim(lean_object* v_Tag_186_, lean_object* v_Mat_187_, lean_object* v_Vec_188_, lean_object* v_motive_189_, lean_object* v_t_190_, lean_object* v_h_191_, lean_object* v_fwd_192_){
_start:
{
lean_object* v___x_193_; 
v___x_193_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_190_, v_fwd_192_);
return v___x_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_bwd_elim___redArg(lean_object* v_t_194_, lean_object* v_bwd_195_){
_start:
{
lean_object* v___x_196_; 
v___x_196_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_194_, v_bwd_195_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_bwd_elim(lean_object* v_Tag_197_, lean_object* v_Mat_198_, lean_object* v_Vec_199_, lean_object* v_motive_200_, lean_object* v_t_201_, lean_object* v_h_202_, lean_object* v_bwd_203_){
_start:
{
lean_object* v___x_204_; 
v___x_204_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_201_, v_bwd_203_);
return v___x_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_row_elim___redArg(lean_object* v_t_205_, lean_object* v_row_206_){
_start:
{
lean_object* v___x_207_; 
v___x_207_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_205_, v_row_206_);
return v___x_207_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_row_elim(lean_object* v_Tag_208_, lean_object* v_Mat_209_, lean_object* v_Vec_210_, lean_object* v_motive_211_, lean_object* v_t_212_, lean_object* v_h_213_, lean_object* v_row_214_){
_start:
{
lean_object* v___x_215_; 
v___x_215_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_212_, v_row_214_);
return v___x_215_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_mom_elim___redArg(lean_object* v_t_216_, lean_object* v_mom_217_){
_start:
{
lean_object* v___x_218_; 
v___x_218_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_216_, v_mom_217_);
return v___x_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_mom_elim(lean_object* v_Tag_219_, lean_object* v_Mat_220_, lean_object* v_Vec_221_, lean_object* v_motive_222_, lean_object* v_t_223_, lean_object* v_h_224_, lean_object* v_mom_225_){
_start:
{
lean_object* v___x_226_; 
v___x_226_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Ins_ctorElim___redArg(v_t_223_, v_mom_225_);
return v___x_226_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__1(lean_object* v_ms_227_, lean_object* v_m_228_, lean_object* v_j_229_){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; 
v___x_230_ = lean_apply_1(v_ms_227_, v_j_229_);
v___x_231_ = lean_apply_1(v_m_228_, v___x_230_);
return v___x_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(lean_object* v_u_232_, lean_object* v_m_233_, lean_object* v_w_234_, lean_object* v_x_235_){
_start:
{
switch(lean_obj_tag(v_x_235_))
{
case 0:
{
lean_object* v_a_236_; lean_object* v___x_237_; 
lean_dec(v_w_234_);
lean_dec(v_m_233_);
v_a_236_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_a_236_);
lean_dec_ref_known(v_x_235_, 1);
v___x_237_ = lean_apply_1(v_u_232_, v_a_236_);
return v___x_237_;
}
case 1:
{
lean_object* v_v_238_; lean_object* v___x_239_; 
lean_dec(v_m_233_);
lean_dec(v_u_232_);
v_v_238_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_v_238_);
lean_dec_ref_known(v_x_235_, 1);
v___x_239_ = lean_apply_1(v_w_234_, v_v_238_);
return v___x_239_;
}
case 2:
{
lean_object* v_c_240_; 
lean_dec(v_w_234_);
lean_dec(v_m_233_);
lean_dec(v_u_232_);
v_c_240_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_c_240_);
lean_dec_ref_known(v_x_235_, 1);
return v_c_240_;
}
case 3:
{
lean_object* v_k_241_; lean_object* v_es_242_; lean_object* v___f_243_; lean_object* v___x_244_; lean_object* v___x_245_; 
v_k_241_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_k_241_);
v_es_242_ = lean_ctor_get(v_x_235_, 1);
lean_inc_ref(v_es_242_);
lean_dec_ref_known(v_x_235_, 2);
v___f_243_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__0), 5, 4);
lean_closure_set(v___f_243_, 0, v_es_242_);
lean_closure_set(v___f_243_, 1, v_u_232_);
lean_closure_set(v___f_243_, 2, v_m_233_);
lean_closure_set(v___f_243_, 3, v_w_234_);
v___x_244_ = l_List_finRange(v_k_241_);
v___x_245_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_244_, v___f_243_);
return v___x_245_;
}
case 4:
{
lean_object* v_00_u03c3_246_; lean_object* v_ms_247_; lean_object* v_e_248_; lean_object* v___f_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___f_252_; 
v_00_u03c3_246_ = lean_ctor_get(v_x_235_, 1);
lean_inc(v_00_u03c3_246_);
v_ms_247_ = lean_ctor_get(v_x_235_, 2);
lean_inc(v_ms_247_);
v_e_248_ = lean_ctor_get(v_x_235_, 3);
lean_inc_ref(v_e_248_);
lean_dec_ref_known(v_x_235_, 4);
lean_inc(v_m_233_);
v___f_249_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__1), 3, 2);
lean_closure_set(v___f_249_, 0, v_ms_247_);
lean_closure_set(v___f_249_, 1, v_m_233_);
v___x_250_ = lean_apply_1(v_00_u03c3_246_, v___f_249_);
v___x_251_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_232_, v_m_233_, v_w_234_, v_e_248_);
v___f_252_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_252_, 0, v___x_250_);
lean_closure_set(v___f_252_, 1, v___x_251_);
return v___f_252_;
}
case 5:
{
lean_object* v_g_253_; lean_object* v_e_254_; lean_object* v___x_255_; lean_object* v___x_256_; 
v_g_253_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_g_253_);
v_e_254_ = lean_ctor_get(v_x_235_, 1);
lean_inc_ref(v_e_254_);
lean_dec_ref_known(v_x_235_, 2);
v___x_255_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_232_, v_m_233_, v_w_234_, v_e_254_);
v___x_256_ = lean_apply_1(v_g_253_, v___x_255_);
return v___x_256_;
}
case 6:
{
lean_object* v_g_257_; lean_object* v_e_258_; lean_object* v_e_x27_259_; lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___f_263_; 
v_g_257_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_g_257_);
v_e_258_ = lean_ctor_get(v_x_235_, 1);
lean_inc_ref(v_e_258_);
v_e_x27_259_ = lean_ctor_get(v_x_235_, 2);
lean_inc_ref(v_e_x27_259_);
lean_dec_ref_known(v_x_235_, 3);
lean_inc(v_w_234_);
lean_inc(v_m_233_);
lean_inc(v_u_232_);
v___x_260_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_232_, v_m_233_, v_w_234_, v_e_258_);
v___x_261_ = lean_apply_1(v_g_257_, v___x_260_);
v___x_262_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_232_, v_m_233_, v_w_234_, v_e_x27_259_);
v___f_263_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_263_, 0, v___x_261_);
lean_closure_set(v___f_263_, 1, v___x_262_);
return v___f_263_;
}
default: 
{
lean_object* v_v_264_; lean_object* v_e_265_; lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___f_268_; 
v_v_264_ = lean_ctor_get(v_x_235_, 0);
lean_inc(v_v_264_);
v_e_265_ = lean_ctor_get(v_x_235_, 1);
lean_inc_ref(v_e_265_);
lean_dec_ref_known(v_x_235_, 2);
lean_inc(v_w_234_);
v___x_266_ = lean_apply_1(v_w_234_, v_v_264_);
v___x_267_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_232_, v_m_233_, v_w_234_, v_e_265_);
v___f_268_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_268_, 0, v___x_266_);
lean_closure_set(v___f_268_, 1, v___x_267_);
return v___f_268_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg___lam__0(lean_object* v_es_269_, lean_object* v_u_270_, lean_object* v_m_271_, lean_object* v_w_272_, lean_object* v_i_273_){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_274_ = lean_apply_1(v_es_269_, v_i_273_);
v___x_275_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_270_, v_m_271_, v_w_272_, v___x_274_);
return v___x_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval(lean_object* v_Tag_276_, lean_object* v_Vec_277_, lean_object* v_u_278_, lean_object* v_m_279_, lean_object* v_w_280_, lean_object* v_x_281_){
_start:
{
lean_object* v___x_282_; 
v___x_282_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v_u_278_, v_m_279_, v_w_280_, v_x_281_);
return v___x_282_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_RE_eval_match__1_splitter___redArg(lean_object* v_x_283_, lean_object* v_h__1_284_, lean_object* v_h__2_285_, lean_object* v_h__3_286_, lean_object* v_h__4_287_, lean_object* v_h__5_288_, lean_object* v_h__6_289_, lean_object* v_h__7_290_, lean_object* v_h__8_291_){
_start:
{
switch(lean_obj_tag(v_x_283_))
{
case 0:
{
lean_object* v_a_292_; lean_object* v___x_293_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
v_a_292_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_a_292_);
lean_dec_ref_known(v_x_283_, 1);
v___x_293_ = lean_apply_1(v_h__1_284_, v_a_292_);
return v___x_293_;
}
case 1:
{
lean_object* v_v_294_; lean_object* v___x_295_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__1_284_);
v_v_294_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_v_294_);
lean_dec_ref_known(v_x_283_, 1);
v___x_295_ = lean_apply_1(v_h__2_285_, v_v_294_);
return v___x_295_;
}
case 2:
{
lean_object* v_c_296_; lean_object* v___x_297_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_c_296_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_c_296_);
lean_dec_ref_known(v_x_283_, 1);
v___x_297_ = lean_apply_1(v_h__3_286_, v_c_296_);
return v___x_297_;
}
case 3:
{
lean_object* v_k_298_; lean_object* v_es_299_; lean_object* v___x_300_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_k_298_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_k_298_);
v_es_299_ = lean_ctor_get(v_x_283_, 1);
lean_inc_ref(v_es_299_);
lean_dec_ref_known(v_x_283_, 2);
v___x_300_ = lean_apply_2(v_h__4_287_, v_k_298_, v_es_299_);
return v___x_300_;
}
case 4:
{
lean_object* v_k_301_; lean_object* v_00_u03c3_302_; lean_object* v_ms_303_; lean_object* v_e_304_; lean_object* v___x_305_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_k_301_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_k_301_);
v_00_u03c3_302_ = lean_ctor_get(v_x_283_, 1);
lean_inc(v_00_u03c3_302_);
v_ms_303_ = lean_ctor_get(v_x_283_, 2);
lean_inc(v_ms_303_);
v_e_304_ = lean_ctor_get(v_x_283_, 3);
lean_inc_ref(v_e_304_);
lean_dec_ref_known(v_x_283_, 4);
v___x_305_ = lean_apply_4(v_h__5_288_, v_k_301_, v_00_u03c3_302_, v_ms_303_, v_e_304_);
return v___x_305_;
}
case 5:
{
lean_object* v_g_306_; lean_object* v_e_307_; lean_object* v___x_308_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__7_290_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_g_306_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_g_306_);
v_e_307_ = lean_ctor_get(v_x_283_, 1);
lean_inc_ref(v_e_307_);
lean_dec_ref_known(v_x_283_, 2);
v___x_308_ = lean_apply_2(v_h__6_289_, v_g_306_, v_e_307_);
return v___x_308_;
}
case 6:
{
lean_object* v_g_309_; lean_object* v_e_310_; lean_object* v_e_x27_311_; lean_object* v___x_312_; 
lean_dec(v_h__8_291_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_g_309_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_g_309_);
v_e_310_ = lean_ctor_get(v_x_283_, 1);
lean_inc_ref(v_e_310_);
v_e_x27_311_ = lean_ctor_get(v_x_283_, 2);
lean_inc_ref(v_e_x27_311_);
lean_dec_ref_known(v_x_283_, 3);
v___x_312_ = lean_apply_3(v_h__7_290_, v_g_309_, v_e_310_, v_e_x27_311_);
return v___x_312_;
}
default: 
{
lean_object* v_v_313_; lean_object* v_e_314_; lean_object* v___x_315_; 
lean_dec(v_h__7_290_);
lean_dec(v_h__6_289_);
lean_dec(v_h__5_288_);
lean_dec(v_h__4_287_);
lean_dec(v_h__3_286_);
lean_dec(v_h__2_285_);
lean_dec(v_h__1_284_);
v_v_313_ = lean_ctor_get(v_x_283_, 0);
lean_inc(v_v_313_);
v_e_314_ = lean_ctor_get(v_x_283_, 1);
lean_inc_ref(v_e_314_);
lean_dec_ref_known(v_x_283_, 2);
v___x_315_ = lean_apply_2(v_h__8_291_, v_v_313_, v_e_314_);
return v___x_315_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_RE_eval_match__1_splitter(lean_object* v_Tag_316_, lean_object* v_Vec_317_, lean_object* v_motive_318_, lean_object* v_x_319_, lean_object* v_h__1_320_, lean_object* v_h__2_321_, lean_object* v_h__3_322_, lean_object* v_h__4_323_, lean_object* v_h__5_324_, lean_object* v_h__6_325_, lean_object* v_h__7_326_, lean_object* v_h__8_327_){
_start:
{
switch(lean_obj_tag(v_x_319_))
{
case 0:
{
lean_object* v_a_328_; lean_object* v___x_329_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
v_a_328_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_a_328_);
lean_dec_ref_known(v_x_319_, 1);
v___x_329_ = lean_apply_1(v_h__1_320_, v_a_328_);
return v___x_329_;
}
case 1:
{
lean_object* v_v_330_; lean_object* v___x_331_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__1_320_);
v_v_330_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_v_330_);
lean_dec_ref_known(v_x_319_, 1);
v___x_331_ = lean_apply_1(v_h__2_321_, v_v_330_);
return v___x_331_;
}
case 2:
{
lean_object* v_c_332_; lean_object* v___x_333_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_c_332_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_c_332_);
lean_dec_ref_known(v_x_319_, 1);
v___x_333_ = lean_apply_1(v_h__3_322_, v_c_332_);
return v___x_333_;
}
case 3:
{
lean_object* v_k_334_; lean_object* v_es_335_; lean_object* v___x_336_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_k_334_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_k_334_);
v_es_335_ = lean_ctor_get(v_x_319_, 1);
lean_inc_ref(v_es_335_);
lean_dec_ref_known(v_x_319_, 2);
v___x_336_ = lean_apply_2(v_h__4_323_, v_k_334_, v_es_335_);
return v___x_336_;
}
case 4:
{
lean_object* v_k_337_; lean_object* v_00_u03c3_338_; lean_object* v_ms_339_; lean_object* v_e_340_; lean_object* v___x_341_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_k_337_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_k_337_);
v_00_u03c3_338_ = lean_ctor_get(v_x_319_, 1);
lean_inc(v_00_u03c3_338_);
v_ms_339_ = lean_ctor_get(v_x_319_, 2);
lean_inc(v_ms_339_);
v_e_340_ = lean_ctor_get(v_x_319_, 3);
lean_inc_ref(v_e_340_);
lean_dec_ref_known(v_x_319_, 4);
v___x_341_ = lean_apply_4(v_h__5_324_, v_k_337_, v_00_u03c3_338_, v_ms_339_, v_e_340_);
return v___x_341_;
}
case 5:
{
lean_object* v_g_342_; lean_object* v_e_343_; lean_object* v___x_344_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__7_326_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_g_342_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_g_342_);
v_e_343_ = lean_ctor_get(v_x_319_, 1);
lean_inc_ref(v_e_343_);
lean_dec_ref_known(v_x_319_, 2);
v___x_344_ = lean_apply_2(v_h__6_325_, v_g_342_, v_e_343_);
return v___x_344_;
}
case 6:
{
lean_object* v_g_345_; lean_object* v_e_346_; lean_object* v_e_x27_347_; lean_object* v___x_348_; 
lean_dec(v_h__8_327_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_g_345_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_g_345_);
v_e_346_ = lean_ctor_get(v_x_319_, 1);
lean_inc_ref(v_e_346_);
v_e_x27_347_ = lean_ctor_get(v_x_319_, 2);
lean_inc_ref(v_e_x27_347_);
lean_dec_ref_known(v_x_319_, 3);
v___x_348_ = lean_apply_3(v_h__7_326_, v_g_345_, v_e_346_, v_e_x27_347_);
return v___x_348_;
}
default: 
{
lean_object* v_v_349_; lean_object* v_e_350_; lean_object* v___x_351_; 
lean_dec(v_h__7_326_);
lean_dec(v_h__6_325_);
lean_dec(v_h__5_324_);
lean_dec(v_h__4_323_);
lean_dec(v_h__3_322_);
lean_dec(v_h__2_321_);
lean_dec(v_h__1_320_);
v_v_349_ = lean_ctor_get(v_x_319_, 0);
lean_inc(v_v_349_);
v_e_350_ = lean_ctor_get(v_x_319_, 1);
lean_inc_ref(v_e_350_);
lean_dec_ref_known(v_x_319_, 2);
v___x_351_ = lean_apply_2(v_h__8_327_, v_v_349_, v_e_350_);
return v___x_351_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg(lean_object* v_net_352_, lean_object* v_fb_353_, lean_object* v_m_354_, lean_object* v_w_355_, lean_object* v_a_356_){
_start:
{
lean_object* v_N_357_; lean_object* v_ins_358_; lean_object* v___x_359_; 
v_N_357_ = lean_ctor_get(v_net_352_, 0);
lean_inc_ref(v_N_357_);
v_ins_358_ = lean_ctor_get(v_net_352_, 1);
lean_inc_ref(v_ins_358_);
lean_inc(v_a_356_);
v___x_359_ = lean_apply_1(v_ins_358_, v_a_356_);
switch(lean_obj_tag(v___x_359_))
{
case 2:
{
lean_object* v_e_360_; lean_object* v___f_361_; lean_object* v___x_362_; 
v_e_360_ = lean_ctor_get(v___x_359_, 0);
lean_inc_ref(v_e_360_);
lean_dec_ref_known(v___x_359_, 1);
lean_inc(v_w_355_);
lean_inc(v_m_354_);
v___f_361_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg___lam__0), 7, 6);
lean_closure_set(v___f_361_, 0, v_N_357_);
lean_closure_set(v___f_361_, 1, v_a_356_);
lean_closure_set(v___f_361_, 2, v_net_352_);
lean_closure_set(v___f_361_, 3, v_fb_353_);
lean_closure_set(v___f_361_, 4, v_m_354_);
lean_closure_set(v___f_361_, 5, v_w_355_);
v___x_362_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v___f_361_, v_m_354_, v_w_355_, v_e_360_);
return v___x_362_;
}
case 3:
{
lean_object* v___x_363_; 
lean_dec_ref_known(v___x_359_, 2);
lean_dec_ref(v_N_357_);
lean_dec(v_a_356_);
lean_dec(v_w_355_);
lean_dec(v_m_354_);
lean_dec(v_fb_353_);
lean_dec_ref(v_net_352_);
v___x_363_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_363_;
}
default: 
{
lean_object* v___x_364_; 
lean_dec_ref(v___x_359_);
lean_dec_ref(v_N_357_);
lean_dec(v_w_355_);
lean_dec(v_m_354_);
lean_dec_ref(v_net_352_);
v___x_364_ = lean_apply_1(v_fb_353_, v_a_356_);
return v___x_364_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg___lam__0(lean_object* v_N_365_, lean_object* v_a_366_, lean_object* v_net_367_, lean_object* v_fb_368_, lean_object* v_m_369_, lean_object* v_w_370_, lean_object* v_b_371_){
_start:
{
lean_object* v_rk_372_; lean_object* v___x_373_; lean_object* v___x_374_; uint8_t v___x_375_; 
v_rk_372_ = lean_ctor_get(v_N_365_, 1);
lean_inc_ref_n(v_rk_372_, 2);
lean_dec_ref(v_N_365_);
lean_inc(v_b_371_);
v___x_373_ = lean_apply_1(v_rk_372_, v_b_371_);
v___x_374_ = lean_apply_1(v_rk_372_, v_a_366_);
v___x_375_ = lean_nat_dec_lt(v___x_373_, v___x_374_);
lean_dec(v___x_374_);
lean_dec(v___x_373_);
if (v___x_375_ == 0)
{
lean_object* v___x_376_; 
lean_dec(v_b_371_);
lean_dec(v_w_370_);
lean_dec(v_m_369_);
lean_dec(v_fb_368_);
lean_dec_ref(v_net_367_);
v___x_376_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_376_;
}
else
{
lean_object* v___x_377_; 
v___x_377_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg(v_net_367_, v_fb_368_, v_m_369_, v_w_370_, v_b_371_);
return v___x_377_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal(lean_object* v_Tag_378_, lean_object* v_Mat_379_, lean_object* v_Vec_380_, lean_object* v_inst_381_, lean_object* v_net_382_, lean_object* v_fb_383_, lean_object* v_m_384_, lean_object* v_w_385_, lean_object* v_a_386_){
_start:
{
lean_object* v___x_387_; 
v___x_387_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___redArg(v_net_382_, v_fb_383_, v_m_384_, v_w_385_, v_a_386_);
return v___x_387_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___boxed(lean_object* v_Tag_388_, lean_object* v_Mat_389_, lean_object* v_Vec_390_, lean_object* v_inst_391_, lean_object* v_net_392_, lean_object* v_fb_393_, lean_object* v_m_394_, lean_object* v_w_395_, lean_object* v_a_396_){
_start:
{
lean_object* v_res_397_; 
v_res_397_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal(v_Tag_388_, v_Mat_389_, v_Vec_390_, v_inst_391_, v_net_392_, v_fb_393_, v_m_394_, v_w_395_, v_a_396_);
lean_dec(v_inst_391_);
return v_res_397_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object* v_x_398_, lean_object* v_h__1_399_, lean_object* v_h__2_400_, lean_object* v_h__3_401_, lean_object* v_h__4_402_){
_start:
{
switch(lean_obj_tag(v_x_398_))
{
case 0:
{
lean_object* v_k_403_; lean_object* v_e_404_; lean_object* v___x_405_; 
lean_dec(v_h__4_402_);
lean_dec(v_h__2_400_);
lean_dec(v_h__1_399_);
v_k_403_ = lean_ctor_get(v_x_398_, 0);
lean_inc(v_k_403_);
v_e_404_ = lean_ctor_get(v_x_398_, 1);
lean_inc_ref(v_e_404_);
lean_dec_ref_known(v_x_398_, 2);
v___x_405_ = lean_apply_2(v_h__3_401_, v_k_403_, v_e_404_);
return v___x_405_;
}
case 1:
{
lean_object* v_k_406_; lean_object* v_e_407_; lean_object* v___x_408_; 
lean_dec(v_h__3_401_);
lean_dec(v_h__2_400_);
lean_dec(v_h__1_399_);
v_k_406_ = lean_ctor_get(v_x_398_, 0);
lean_inc(v_k_406_);
v_e_407_ = lean_ctor_get(v_x_398_, 1);
lean_inc_ref(v_e_407_);
lean_dec_ref_known(v_x_398_, 2);
v___x_408_ = lean_apply_2(v_h__4_402_, v_k_406_, v_e_407_);
return v___x_408_;
}
case 2:
{
lean_object* v_e_409_; lean_object* v___x_410_; 
lean_dec(v_h__4_402_);
lean_dec(v_h__3_401_);
lean_dec(v_h__2_400_);
v_e_409_ = lean_ctor_get(v_x_398_, 0);
lean_inc_ref(v_e_409_);
lean_dec_ref_known(v_x_398_, 1);
v___x_410_ = lean_apply_1(v_h__1_399_, v_e_409_);
return v___x_410_;
}
default: 
{
lean_object* v_e_411_; lean_object* v_e_x27_412_; lean_object* v___x_413_; 
lean_dec(v_h__4_402_);
lean_dec(v_h__3_401_);
lean_dec(v_h__1_399_);
v_e_411_ = lean_ctor_get(v_x_398_, 0);
lean_inc_ref(v_e_411_);
v_e_x27_412_ = lean_ctor_get(v_x_398_, 1);
lean_inc_ref(v_e_x27_412_);
lean_dec_ref_known(v_x_398_, 2);
v___x_413_ = lean_apply_2(v_h__2_400_, v_e_411_, v_e_x27_412_);
return v___x_413_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object* v_Tag_414_, lean_object* v_Mat_415_, lean_object* v_Vec_416_, lean_object* v_motive_417_, lean_object* v_x_418_, lean_object* v_h__1_419_, lean_object* v_h__2_420_, lean_object* v_h__3_421_, lean_object* v_h__4_422_){
_start:
{
switch(lean_obj_tag(v_x_418_))
{
case 0:
{
lean_object* v_k_423_; lean_object* v_e_424_; lean_object* v___x_425_; 
lean_dec(v_h__4_422_);
lean_dec(v_h__2_420_);
lean_dec(v_h__1_419_);
v_k_423_ = lean_ctor_get(v_x_418_, 0);
lean_inc(v_k_423_);
v_e_424_ = lean_ctor_get(v_x_418_, 1);
lean_inc_ref(v_e_424_);
lean_dec_ref_known(v_x_418_, 2);
v___x_425_ = lean_apply_2(v_h__3_421_, v_k_423_, v_e_424_);
return v___x_425_;
}
case 1:
{
lean_object* v_k_426_; lean_object* v_e_427_; lean_object* v___x_428_; 
lean_dec(v_h__3_421_);
lean_dec(v_h__2_420_);
lean_dec(v_h__1_419_);
v_k_426_ = lean_ctor_get(v_x_418_, 0);
lean_inc(v_k_426_);
v_e_427_ = lean_ctor_get(v_x_418_, 1);
lean_inc_ref(v_e_427_);
lean_dec_ref_known(v_x_418_, 2);
v___x_428_ = lean_apply_2(v_h__4_422_, v_k_426_, v_e_427_);
return v___x_428_;
}
case 2:
{
lean_object* v_e_429_; lean_object* v___x_430_; 
lean_dec(v_h__4_422_);
lean_dec(v_h__3_421_);
lean_dec(v_h__2_420_);
v_e_429_ = lean_ctor_get(v_x_418_, 0);
lean_inc_ref(v_e_429_);
lean_dec_ref_known(v_x_418_, 1);
v___x_430_ = lean_apply_1(v_h__1_419_, v_e_429_);
return v___x_430_;
}
default: 
{
lean_object* v_e_431_; lean_object* v_e_x27_432_; lean_object* v___x_433_; 
lean_dec(v_h__4_422_);
lean_dec(v_h__3_421_);
lean_dec(v_h__1_419_);
v_e_431_ = lean_ctor_get(v_x_418_, 0);
lean_inc_ref(v_e_431_);
v_e_x27_432_ = lean_ctor_get(v_x_418_, 1);
lean_inc_ref(v_e_x27_432_);
lean_dec_ref_known(v_x_418_, 2);
v___x_433_ = lean_apply_2(v_h__2_420_, v_e_431_, v_e_x27_432_);
return v___x_433_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ev___redArg(lean_object* v_inst_434_, lean_object* v_net_435_, lean_object* v_fb_436_, lean_object* v_m_437_, lean_object* v_w_438_, lean_object* v_e_439_){
_start:
{
lean_object* v___x_440_; lean_object* v___x_441_; 
lean_inc(v_w_438_);
lean_inc(v_m_437_);
v___x_440_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_rowVal___boxed), 9, 8);
lean_closure_set(v___x_440_, 0, lean_box(0));
lean_closure_set(v___x_440_, 1, lean_box(0));
lean_closure_set(v___x_440_, 2, lean_box(0));
lean_closure_set(v___x_440_, 3, v_inst_434_);
lean_closure_set(v___x_440_, 4, v_net_435_);
lean_closure_set(v___x_440_, 5, v_fb_436_);
lean_closure_set(v___x_440_, 6, v_m_437_);
lean_closure_set(v___x_440_, 7, v_w_438_);
v___x_441_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_RE_eval___redArg(v___x_440_, v_m_437_, v_w_438_, v_e_439_);
return v___x_441_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ev(lean_object* v_Tag_442_, lean_object* v_Mat_443_, lean_object* v_Vec_444_, lean_object* v_inst_445_, lean_object* v_net_446_, lean_object* v_fb_447_, lean_object* v_m_448_, lean_object* v_w_449_, lean_object* v_e_450_){
_start:
{
lean_object* v___x_451_; 
v___x_451_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ev___redArg(v_inst_445_, v_net_446_, v_fb_447_, v_m_448_, v_w_449_, v_e_450_);
return v___x_451_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter___redArg(lean_object* v_x_452_, lean_object* v_h__1_453_, lean_object* v_h__2_454_, lean_object* v_h__3_455_, lean_object* v_h__4_456_){
_start:
{
switch(lean_obj_tag(v_x_452_))
{
case 0:
{
lean_object* v_k_457_; lean_object* v_e_458_; lean_object* v___x_459_; 
lean_dec(v_h__4_456_);
lean_dec(v_h__3_455_);
lean_dec(v_h__2_454_);
v_k_457_ = lean_ctor_get(v_x_452_, 0);
lean_inc(v_k_457_);
v_e_458_ = lean_ctor_get(v_x_452_, 1);
lean_inc_ref(v_e_458_);
lean_dec_ref_known(v_x_452_, 2);
v___x_459_ = lean_apply_2(v_h__1_453_, v_k_457_, v_e_458_);
return v___x_459_;
}
case 1:
{
lean_object* v_k_460_; lean_object* v_e_461_; lean_object* v___x_462_; 
lean_dec(v_h__4_456_);
lean_dec(v_h__3_455_);
lean_dec(v_h__1_453_);
v_k_460_ = lean_ctor_get(v_x_452_, 0);
lean_inc(v_k_460_);
v_e_461_ = lean_ctor_get(v_x_452_, 1);
lean_inc_ref(v_e_461_);
lean_dec_ref_known(v_x_452_, 2);
v___x_462_ = lean_apply_2(v_h__2_454_, v_k_460_, v_e_461_);
return v___x_462_;
}
case 2:
{
lean_object* v_e_463_; lean_object* v___x_464_; 
lean_dec(v_h__4_456_);
lean_dec(v_h__2_454_);
lean_dec(v_h__1_453_);
v_e_463_ = lean_ctor_get(v_x_452_, 0);
lean_inc_ref(v_e_463_);
lean_dec_ref_known(v_x_452_, 1);
v___x_464_ = lean_apply_1(v_h__3_455_, v_e_463_);
return v___x_464_;
}
default: 
{
lean_object* v_e_465_; lean_object* v_e_x27_466_; lean_object* v___x_467_; 
lean_dec(v_h__3_455_);
lean_dec(v_h__2_454_);
lean_dec(v_h__1_453_);
v_e_465_ = lean_ctor_get(v_x_452_, 0);
lean_inc_ref(v_e_465_);
v_e_x27_466_ = lean_ctor_get(v_x_452_, 1);
lean_inc_ref(v_e_x27_466_);
lean_dec_ref_known(v_x_452_, 2);
v___x_467_ = lean_apply_2(v_h__4_456_, v_e_465_, v_e_x27_466_);
return v___x_467_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Defs_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter(lean_object* v_Tag_468_, lean_object* v_Mat_469_, lean_object* v_Vec_470_, lean_object* v_motive_471_, lean_object* v_x_472_, lean_object* v_h__1_473_, lean_object* v_h__2_474_, lean_object* v_h__3_475_, lean_object* v_h__4_476_){
_start:
{
switch(lean_obj_tag(v_x_472_))
{
case 0:
{
lean_object* v_k_477_; lean_object* v_e_478_; lean_object* v___x_479_; 
lean_dec(v_h__4_476_);
lean_dec(v_h__3_475_);
lean_dec(v_h__2_474_);
v_k_477_ = lean_ctor_get(v_x_472_, 0);
lean_inc(v_k_477_);
v_e_478_ = lean_ctor_get(v_x_472_, 1);
lean_inc_ref(v_e_478_);
lean_dec_ref_known(v_x_472_, 2);
v___x_479_ = lean_apply_2(v_h__1_473_, v_k_477_, v_e_478_);
return v___x_479_;
}
case 1:
{
lean_object* v_k_480_; lean_object* v_e_481_; lean_object* v___x_482_; 
lean_dec(v_h__4_476_);
lean_dec(v_h__3_475_);
lean_dec(v_h__1_473_);
v_k_480_ = lean_ctor_get(v_x_472_, 0);
lean_inc(v_k_480_);
v_e_481_ = lean_ctor_get(v_x_472_, 1);
lean_inc_ref(v_e_481_);
lean_dec_ref_known(v_x_472_, 2);
v___x_482_ = lean_apply_2(v_h__2_474_, v_k_480_, v_e_481_);
return v___x_482_;
}
case 2:
{
lean_object* v_e_483_; lean_object* v___x_484_; 
lean_dec(v_h__4_476_);
lean_dec(v_h__2_474_);
lean_dec(v_h__1_473_);
v_e_483_ = lean_ctor_get(v_x_472_, 0);
lean_inc_ref(v_e_483_);
lean_dec_ref_known(v_x_472_, 1);
v___x_484_ = lean_apply_1(v_h__3_475_, v_e_483_);
return v___x_484_;
}
default: 
{
lean_object* v_e_485_; lean_object* v_e_x27_486_; lean_object* v___x_487_; 
lean_dec(v_h__3_475_);
lean_dec(v_h__2_474_);
lean_dec(v_h__1_473_);
v_e_485_ = lean_ctor_get(v_x_472_, 0);
lean_inc_ref(v_e_485_);
v_e_x27_486_ = lean_ctor_get(v_x_472_, 1);
lean_inc_ref(v_e_x27_486_);
lean_dec_ref_known(v_x_472_, 2);
v___x_487_ = lean_apply_2(v_h__4_476_, v_e_485_, v_e_x27_486_);
return v___x_487_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg(lean_object* v_net_489_, lean_object* v_00_u03b5_490_){
_start:
{
lean_object* v_00_u03b2_u2081_491_; lean_object* v_00_u03b2_u2082_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
v_00_u03b2_u2081_491_ = lean_ctor_get(v_net_489_, 5);
v_00_u03b2_u2082_492_ = lean_ctor_get(v_net_489_, 6);
v___x_493_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___closed__0));
v___x_494_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_inc(v_00_u03b2_u2082_492_);
lean_inc(v_00_u03b2_u2081_491_);
v___x_495_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_495_, 0, v___x_493_);
lean_ctor_set(v___x_495_, 1, v___x_493_);
lean_ctor_set(v___x_495_, 2, v___x_493_);
lean_ctor_set(v___x_495_, 3, v___x_494_);
lean_ctor_set(v___x_495_, 4, v_00_u03b2_u2081_491_);
lean_ctor_set(v___x_495_, 5, v_00_u03b2_u2082_492_);
lean_ctor_set(v___x_495_, 6, v_00_u03b5_490_);
return v___x_495_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg___boxed(lean_object* v_net_496_, lean_object* v_00_u03b5_497_){
_start:
{
lean_object* v_res_498_; 
v_res_498_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg(v_net_496_, v_00_u03b5_497_);
lean_dec_ref(v_net_496_);
return v_res_498_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg(lean_object* v_Tag_499_, lean_object* v_Mat_500_, lean_object* v_Vec_501_, lean_object* v_inst_502_, lean_object* v_net_503_, lean_object* v_00_u03b5_504_){
_start:
{
lean_object* v___x_505_; 
v___x_505_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___redArg(v_net_503_, v_00_u03b5_504_);
return v___x_505_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg___boxed(lean_object* v_Tag_506_, lean_object* v_Mat_507_, lean_object* v_Vec_508_, lean_object* v_inst_509_, lean_object* v_net_510_, lean_object* v_00_u03b5_511_){
_start:
{
lean_object* v_res_512_; 
v_res_512_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_acfg(v_Tag_506_, v_Mat_507_, v_Vec_508_, v_inst_509_, v_net_510_, v_00_u03b5_511_);
lean_dec_ref(v_net_510_);
lean_dec(v_inst_509_);
return v_res_512_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W___redArg(lean_object* v_S_513_, lean_object* v_k_514_, lean_object* v_a_515_, lean_object* v_a_516_){
_start:
{
lean_object* v_mat_517_; lean_object* v___x_518_; lean_object* v_weight_519_; lean_object* v___x_520_; 
v_mat_517_ = lean_ctor_get(v_S_513_, 0);
lean_inc_ref(v_mat_517_);
lean_dec_ref(v_S_513_);
v___x_518_ = lean_apply_1(v_mat_517_, v_k_514_);
v_weight_519_ = lean_ctor_get(v___x_518_, 0);
lean_inc(v_weight_519_);
lean_dec_ref(v___x_518_);
v___x_520_ = lean_apply_2(v_weight_519_, v_a_515_, v_a_516_);
return v___x_520_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W(lean_object* v_Mat_521_, lean_object* v_Vec_522_, lean_object* v_n_523_, lean_object* v_S_524_, lean_object* v_k_525_, lean_object* v_a_526_, lean_object* v_a_527_){
_start:
{
lean_object* v___x_528_; 
v___x_528_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W___redArg(v_S_524_, v_k_525_, v_a_526_, v_a_527_);
return v___x_528_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W___boxed(lean_object* v_Mat_529_, lean_object* v_Vec_530_, lean_object* v_n_531_, lean_object* v_S_532_, lean_object* v_k_533_, lean_object* v_a_534_, lean_object* v_a_535_){
_start:
{
lean_object* v_res_536_; 
v_res_536_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_State_W(v_Mat_529_, v_Vec_530_, v_n_531_, v_S_532_, v_k_533_, v_a_534_, v_a_535_);
lean_dec(v_n_531_);
return v_res_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0(void){
_start:
{
lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; 
v___x_537_ = lean_unsigned_to_nat(1u);
v___x_538_ = lean_unsigned_to_nat(0u);
v___x_539_ = lean_nat_mod(v___x_538_, v___x_537_);
return v___x_539_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg(lean_object* v_S_540_, lean_object* v_v_541_, lean_object* v_i_542_){
_start:
{
lean_object* v_vec_543_; lean_object* v___x_544_; lean_object* v_weight_545_; lean_object* v___x_546_; lean_object* v___x_547_; 
v_vec_543_ = lean_ctor_get(v_S_540_, 1);
lean_inc_ref(v_vec_543_);
lean_dec_ref(v_S_540_);
v___x_544_ = lean_apply_1(v_vec_543_, v_v_541_);
v_weight_545_ = lean_ctor_get(v___x_544_, 0);
lean_inc(v_weight_545_);
lean_dec_ref(v___x_544_);
v___x_546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg___closed__0);
v___x_547_ = lean_apply_2(v_weight_545_, v_i_542_, v___x_546_);
return v___x_547_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w(lean_object* v_Mat_548_, lean_object* v_Vec_549_, lean_object* v_n_550_, lean_object* v_S_551_, lean_object* v_v_552_, lean_object* v_i_553_){
_start:
{
lean_object* v___x_554_; 
v___x_554_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___redArg(v_S_551_, v_v_552_, v_i_553_);
return v___x_554_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w___boxed(lean_object* v_Mat_555_, lean_object* v_Vec_556_, lean_object* v_n_557_, lean_object* v_S_558_, lean_object* v_v_559_, lean_object* v_i_560_){
_start:
{
lean_object* v_res_561_; 
v_res_561_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_State_w(v_Mat_555_, v_Vec_556_, v_n_557_, v_S_558_, v_v_559_, v_i_560_);
lean_dec(v_n_557_);
return v_res_561_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___redArg(lean_object* v_net_562_, lean_object* v_g_563_, lean_object* v_v_564_, lean_object* v_a_565_){
_start:
{
lean_object* v_vinit_566_; lean_object* v___x_567_; 
v_vinit_566_ = lean_ctor_get(v_net_562_, 4);
lean_inc_ref(v_vinit_566_);
lean_dec_ref(v_net_562_);
lean_inc(v_v_564_);
v___x_567_ = lean_apply_1(v_vinit_566_, v_v_564_);
if (lean_obj_tag(v___x_567_) == 0)
{
lean_object* v___x_568_; 
v___x_568_ = lean_apply_2(v_g_563_, v_v_564_, v_a_565_);
return v___x_568_;
}
else
{
lean_object* v_val_569_; 
lean_dec(v_a_565_);
lean_dec(v_v_564_);
lean_dec(v_g_563_);
v_val_569_ = lean_ctor_get(v___x_567_, 0);
lean_inc(v_val_569_);
lean_dec_ref_known(v___x_567_, 1);
return v_val_569_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec(lean_object* v_Tag_570_, lean_object* v_Mat_571_, lean_object* v_Vec_572_, lean_object* v_inst_573_, lean_object* v_net_574_, lean_object* v_n_575_, lean_object* v_g_576_, lean_object* v_v_577_, lean_object* v_a_578_){
_start:
{
lean_object* v___x_579_; 
v___x_579_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___redArg(v_net_574_, v_g_576_, v_v_577_, v_a_578_);
return v___x_579_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___boxed(lean_object* v_Tag_580_, lean_object* v_Mat_581_, lean_object* v_Vec_582_, lean_object* v_inst_583_, lean_object* v_net_584_, lean_object* v_n_585_, lean_object* v_g_586_, lean_object* v_v_587_, lean_object* v_a_588_){
_start:
{
lean_object* v_res_589_; 
v_res_589_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec(v_Tag_580_, v_Mat_581_, v_Vec_582_, v_inst_583_, v_net_584_, v_n_585_, v_g_586_, v_v_587_, v_a_588_);
lean_dec(v_n_585_);
lean_dec(v_inst_583_);
return v_res_589_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__0(lean_object* v_W_u2080_590_, lean_object* v_k_591_){
_start:
{
lean_object* v___x_592_; lean_object* v___x_593_; 
v___x_592_ = lean_apply_1(v_W_u2080_590_, v_k_591_);
v___x_593_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___x_592_);
return v___x_593_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1(lean_object* v_net_594_, lean_object* v_g_595_, lean_object* v_v_596_, lean_object* v_i_597_, lean_object* v_x_598_){
_start:
{
lean_object* v___x_599_; 
v___x_599_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_initVec___redArg(v_net_594_, v_g_595_, v_v_596_, v_i_597_);
return v___x_599_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1___boxed(lean_object* v_net_600_, lean_object* v_g_601_, lean_object* v_v_602_, lean_object* v_i_603_, lean_object* v_x_604_){
_start:
{
lean_object* v_res_605_; 
v_res_605_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1(v_net_600_, v_g_601_, v_v_602_, v_i_603_, v_x_604_);
lean_dec(v_x_604_);
return v_res_605_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__2(lean_object* v_net_606_, lean_object* v_g_607_, lean_object* v_v_608_){
_start:
{
lean_object* v___f_609_; lean_object* v___x_610_; 
v___f_609_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__1___boxed), 5, 3);
lean_closure_set(v___f_609_, 0, v_net_606_);
lean_closure_set(v___f_609_, 1, v_g_607_);
lean_closure_set(v___f_609_, 2, v_v_608_);
v___x_610_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___f_609_);
return v___x_610_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg(lean_object* v_net_611_, lean_object* v_W_u2080_612_, lean_object* v_g_613_){
_start:
{
lean_object* v___f_614_; lean_object* v___f_615_; lean_object* v___x_616_; 
v___f_614_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__0), 2, 1);
lean_closure_set(v___f_614_, 0, v_W_u2080_612_);
v___f_615_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg___lam__2), 3, 2);
lean_closure_set(v___f_615_, 0, v_net_611_);
lean_closure_set(v___f_615_, 1, v_g_613_);
v___x_616_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_616_, 0, v___f_614_);
lean_ctor_set(v___x_616_, 1, v___f_615_);
return v___x_616_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init(lean_object* v_Tag_617_, lean_object* v_Mat_618_, lean_object* v_Vec_619_, lean_object* v_inst_620_, lean_object* v_net_621_, lean_object* v_n_622_, lean_object* v_W_u2080_623_, lean_object* v_g_624_){
_start:
{
lean_object* v___x_625_; 
v___x_625_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___redArg(v_net_621_, v_W_u2080_623_, v_g_624_);
return v___x_625_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init___boxed(lean_object* v_Tag_626_, lean_object* v_Mat_627_, lean_object* v_Vec_628_, lean_object* v_inst_629_, lean_object* v_net_630_, lean_object* v_n_631_, lean_object* v_W_u2080_632_, lean_object* v_g_633_){
_start:
{
lean_object* v_res_634_; 
v_res_634_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_init(v_Tag_626_, v_Mat_627_, v_Vec_628_, v_inst_629_, v_net_630_, v_n_631_, v_W_u2080_632_, v_g_633_);
lean_dec(v_n_631_);
lean_dec(v_inst_629_);
return v_res_634_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_LinProg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_LinProg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
