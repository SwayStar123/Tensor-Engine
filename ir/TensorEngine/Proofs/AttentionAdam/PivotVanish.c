// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.PivotVanish
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.StepOne public import TensorEngine.Proofs.Blocks.GaussLin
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg___lam__0(lean_object* v_c_1_, lean_object* v_00_u03ba_2_, lean_object* v_b_3_, lean_object* v_p_4_){
_start:
{
lean_object* v_x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
v_x_5_ = lean_ctor_get(v_c_1_, 2);
lean_inc(v_x_5_);
lean_dec_ref(v_c_1_);
lean_inc(v_p_4_);
v___x_6_ = lean_apply_1(v_00_u03ba_2_, v_p_4_);
v___x_7_ = lean_apply_2(v_x_5_, v_p_4_, v_b_3_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg(lean_object* v_S_9_, lean_object* v_c_10_, lean_object* v_00_u03ba_11_, lean_object* v_b_12_){
_start:
{
lean_object* v___f_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg___lam__0), 4, 3);
lean_closure_set(v___f_13_, 0, v_c_10_);
lean_closure_set(v___f_13_, 1, v_00_u03ba_11_);
lean_closure_set(v___f_13_, 2, v_b_12_);
v___x_14_ = l_List_finRange(v_S_9_);
v___x_15_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_14_, v___f_13_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok(lean_object* v_S_16_, lean_object* v_d_17_, lean_object* v_c_18_, lean_object* v_00_u03ba_19_, lean_object* v_b_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___redArg(v_S_16_, v_c_18_, v_00_u03ba_19_, v_b_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___boxed(lean_object* v_S_22_, lean_object* v_d_23_, lean_object* v_c_24_, lean_object* v_00_u03ba_25_, lean_object* v_b_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok(v_S_22_, v_d_23_, v_c_24_, v_00_u03ba_25_, v_b_26_);
lean_dec(v_d_23_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok___redArg(lean_object* v_S_28_, lean_object* v_d_29_, lean_object* v_c_30_, lean_object* v_00_u03ba_31_, lean_object* v_00_u03be_32_){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
lean_inc(v_d_29_);
lean_inc(v_S_28_);
v___x_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_kTok___boxed), 5, 4);
lean_closure_set(v___x_33_, 0, v_S_28_);
lean_closure_set(v___x_33_, 1, v_d_29_);
lean_closure_set(v___x_33_, 2, v_c_30_);
lean_closure_set(v___x_33_, 3, v_00_u03ba_31_);
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_eTok___redArg(v_S_28_, v_d_29_, v___x_33_, v_00_u03be_32_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok(lean_object* v_S_35_, lean_object* v_d_36_, lean_object* v_c_37_, lean_object* v_T_38_, lean_object* v_00_u03ba_39_, lean_object* v_00_u03be_40_){
_start:
{
lean_object* v___x_41_; 
v___x_41_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok___redArg(v_S_35_, v_d_36_, v_c_37_, v_00_u03ba_39_, v_00_u03be_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok___boxed(lean_object* v_S_42_, lean_object* v_d_43_, lean_object* v_c_44_, lean_object* v_T_45_, lean_object* v_00_u03ba_46_, lean_object* v_00_u03be_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_cTok(v_S_42_, v_d_43_, v_c_44_, v_T_45_, v_00_u03ba_46_, v_00_u03be_47_);
lean_dec(v_T_45_);
return v_res_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_StepOne(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GaussLin(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotVanish(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_StepOne(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_GaussLin(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
