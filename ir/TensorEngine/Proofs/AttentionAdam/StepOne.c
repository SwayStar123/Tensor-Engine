// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.StepOne
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.PivotInit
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
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0(lean_object* v_v_1_, lean_object* v_S_2_, lean_object* v_d_3_, lean_object* v_00_u03be_4_, lean_object* v_b_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; 
lean_inc(v_b_5_);
v___x_6_ = lean_apply_1(v_v_1_, v_b_5_);
v___x_7_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_7_, 0, v_b_5_);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_2_, v_d_3_, v___x_7_);
lean_dec_ref_known(v___x_7_, 1);
v___x_9_ = lean_apply_1(v_00_u03be_4_, v___x_8_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v___x_6_);
lean_closure_set(v___f_10_, 1, v___x_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0___boxed(lean_object* v_v_11_, lean_object* v_S_12_, lean_object* v_d_13_, lean_object* v_00_u03be_14_, lean_object* v_b_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0(v_v_11_, v_S_12_, v_d_13_, v_00_u03be_14_, v_b_15_);
lean_dec(v_d_13_);
lean_dec(v_S_12_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(lean_object* v_S_17_, lean_object* v_d_18_, lean_object* v_v_19_, lean_object* v_00_u03be_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
lean_inc(v_d_18_);
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_21_, 0, v_v_19_);
lean_closure_set(v___f_21_, 1, v_S_17_);
lean_closure_set(v___f_21_, 2, v_d_18_);
lean_closure_set(v___f_21_, 3, v_00_u03be_20_);
v___x_22_ = l_List_finRange(v_d_18_);
v___x_23_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_22_, v___f_21_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok(lean_object* v_S_24_, lean_object* v_d_25_, lean_object* v_T_26_, lean_object* v_v_27_, lean_object* v_00_u03be_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(v_S_24_, v_d_25_, v_v_27_, v_00_u03be_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___boxed(lean_object* v_S_30_, lean_object* v_d_31_, lean_object* v_T_32_, lean_object* v_v_33_, lean_object* v_00_u03be_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok(v_S_30_, v_d_31_, v_T_32_, v_v_33_, v_00_u03be_34_);
lean_dec(v_T_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok___redArg(lean_object* v_S_36_, lean_object* v_d_37_, lean_object* v_c_38_, lean_object* v_p_39_, lean_object* v_00_u03be_40_){
_start:
{
lean_object* v_x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v_x_41_ = lean_ctor_get(v_c_38_, 2);
lean_inc(v_x_41_);
lean_dec_ref(v_c_38_);
v___x_42_ = lean_apply_1(v_x_41_, v_p_39_);
v___x_43_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(v_S_36_, v_d_37_, v___x_42_, v_00_u03be_40_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok(lean_object* v_S_44_, lean_object* v_d_45_, lean_object* v_c_46_, lean_object* v_T_47_, lean_object* v_p_48_, lean_object* v_00_u03be_49_){
_start:
{
lean_object* v___x_50_; 
v___x_50_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok___redArg(v_S_44_, v_d_45_, v_c_46_, v_p_48_, v_00_u03be_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok___boxed(lean_object* v_S_51_, lean_object* v_d_52_, lean_object* v_c_53_, lean_object* v_T_54_, lean_object* v_p_55_, lean_object* v_00_u03be_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_hTok(v_S_51_, v_d_52_, v_c_53_, v_T_54_, v_p_55_, v_00_u03be_56_);
lean_dec(v_T_54_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter___redArg(lean_object* v_o_58_, lean_object* v_h__1_59_, lean_object* v_h__2_60_){
_start:
{
if (lean_obj_tag(v_o_58_) == 0)
{
lean_object* v_00_u03bc_61_; lean_object* v_p_62_; lean_object* v___x_63_; 
lean_dec(v_h__2_60_);
v_00_u03bc_61_ = lean_ctor_get(v_o_58_, 0);
lean_inc(v_00_u03bc_61_);
v_p_62_ = lean_ctor_get(v_o_58_, 1);
lean_inc(v_p_62_);
lean_dec_ref_known(v_o_58_, 2);
v___x_63_ = lean_apply_2(v_h__1_59_, v_00_u03bc_61_, v_p_62_);
return v___x_63_;
}
else
{
lean_object* v___x_64_; lean_object* v___x_65_; 
lean_dec(v_h__1_59_);
v___x_64_ = lean_box(0);
v___x_65_ = lean_apply_1(v_h__2_60_, v___x_64_);
return v___x_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter(lean_object* v_S_66_, lean_object* v_motive_67_, lean_object* v_o_68_, lean_object* v_h__1_69_, lean_object* v_h__2_70_){
_start:
{
if (lean_obj_tag(v_o_68_) == 0)
{
lean_object* v_00_u03bc_71_; lean_object* v_p_72_; lean_object* v___x_73_; 
lean_dec(v_h__2_70_);
v_00_u03bc_71_ = lean_ctor_get(v_o_68_, 0);
lean_inc(v_00_u03bc_71_);
v_p_72_ = lean_ctor_get(v_o_68_, 1);
lean_inc(v_p_72_);
lean_dec_ref_known(v_o_68_, 2);
v___x_73_ = lean_apply_2(v_h__1_69_, v_00_u03bc_71_, v_p_72_);
return v___x_73_;
}
else
{
lean_object* v___x_74_; lean_object* v___x_75_; 
lean_dec(v_h__1_69_);
v___x_74_ = lean_box(0);
v___x_75_ = lean_apply_1(v_h__2_70_, v___x_74_);
return v___x_75_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter___boxed(lean_object* v_S_76_, lean_object* v_motive_77_, lean_object* v_o_78_, lean_object* v_h__1_79_, lean_object* v_h__2_80_){
_start:
{
lean_object* v_res_81_; 
v_res_81_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_StepOne_0__TensorEngine_Programs_AttentionAdam_Prog_sHist_match__1_splitter(v_S_76_, v_motive_77_, v_o_78_, v_h__1_79_, v_h__2_80_);
lean_dec(v_S_76_);
return v_res_81_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotInit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_StepOne(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotInit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
