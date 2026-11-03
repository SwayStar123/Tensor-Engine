// Lean compiler output
// Module: TensorEngine.Proofs.NetLaw.AttentionAdam
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.Limit public import TensorEngine.Proofs.NetLaw.AttnLaw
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
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg(lean_object* v_00_u03b8_1_){
_start:
{
lean_object* v_snd_2_; lean_object* v_snd_3_; lean_object* v_snd_4_; lean_object* v_snd_5_; lean_object* v_fst_6_; lean_object* v_fst_7_; lean_object* v_fst_8_; lean_object* v_fst_9_; lean_object* v_snd_10_; lean_object* v___x_11_; 
v_snd_2_ = lean_ctor_get(v_00_u03b8_1_, 1);
v_snd_3_ = lean_ctor_get(v_snd_2_, 1);
v_snd_4_ = lean_ctor_get(v_snd_3_, 1);
v_snd_5_ = lean_ctor_get(v_snd_4_, 1);
v_fst_6_ = lean_ctor_get(v_00_u03b8_1_, 0);
v_fst_7_ = lean_ctor_get(v_snd_2_, 0);
v_fst_8_ = lean_ctor_get(v_snd_3_, 0);
v_fst_9_ = lean_ctor_get(v_snd_5_, 0);
v_snd_10_ = lean_ctor_get(v_snd_5_, 1);
lean_inc(v_snd_10_);
lean_inc(v_fst_9_);
lean_inc(v_fst_8_);
lean_inc(v_fst_7_);
lean_inc(v_fst_6_);
v___x_11_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_11_, 0, v_fst_6_);
lean_ctor_set(v___x_11_, 1, v_fst_7_);
lean_ctor_set(v___x_11_, 2, v_fst_8_);
lean_ctor_set(v___x_11_, 3, v_fst_9_);
lean_ctor_set(v___x_11_, 4, v_snd_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg___boxed(lean_object* v_00_u03b8_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg(v_00_u03b8_12_);
lean_dec_ref(v_00_u03b8_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet(lean_object* v_d_14_, lean_object* v_n_15_, lean_object* v_00_u03b8_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___redArg(v_00_u03b8_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet___boxed(lean_object* v_d_18_, lean_object* v_n_19_, lean_object* v_00_u03b8_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnNet(v_d_18_, v_n_19_, v_00_u03b8_20_);
lean_dec_ref(v_00_u03b8_20_);
lean_dec(v_n_19_);
lean_dec(v_d_18_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg___lam__0(lean_object* v_00_u03b8_22_, lean_object* v_x_23_, lean_object* v_p_24_, lean_object* v_i_25_, lean_object* v_a_26_){
_start:
{
lean_object* v_snd_27_; lean_object* v_snd_28_; lean_object* v_snd_29_; lean_object* v_fst_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___f_33_; 
v_snd_27_ = lean_ctor_get(v_00_u03b8_22_, 1);
lean_inc(v_snd_27_);
lean_dec_ref(v_00_u03b8_22_);
v_snd_28_ = lean_ctor_get(v_snd_27_, 1);
lean_inc(v_snd_28_);
lean_dec(v_snd_27_);
v_snd_29_ = lean_ctor_get(v_snd_28_, 1);
lean_inc(v_snd_29_);
lean_dec(v_snd_28_);
v_fst_30_ = lean_ctor_get(v_snd_29_, 0);
lean_inc(v_fst_30_);
lean_dec(v_snd_29_);
lean_inc(v_a_26_);
v___x_31_ = lean_apply_2(v_x_23_, v_p_24_, v_a_26_);
v___x_32_ = lean_apply_2(v_fst_30_, v_i_25_, v_a_26_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v___x_31_);
lean_closure_set(v___f_33_, 1, v___x_32_);
return v___f_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg(lean_object* v_d_34_, lean_object* v_x_35_, lean_object* v_00_u03b8_36_, lean_object* v_p_37_, lean_object* v_i_38_){
_start:
{
lean_object* v___f_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg___lam__0), 5, 4);
lean_closure_set(v___f_39_, 0, v_00_u03b8_36_);
lean_closure_set(v___f_39_, 1, v_x_35_);
lean_closure_set(v___f_39_, 2, v_p_37_);
lean_closure_set(v___f_39_, 3, v_i_38_);
v___x_40_ = l_List_finRange(v_d_34_);
v___x_41_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_GaussianCond_form_spec__0___redArg(v___x_40_, v___f_39_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok(lean_object* v_S_42_, lean_object* v_d_43_, lean_object* v_x_44_, lean_object* v_n_45_, lean_object* v_00_u03b8_46_, lean_object* v_p_47_, lean_object* v_i_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___redArg(v_d_43_, v_x_44_, v_00_u03b8_46_, v_p_47_, v_i_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok___boxed(lean_object* v_S_50_, lean_object* v_d_51_, lean_object* v_x_52_, lean_object* v_n_53_, lean_object* v_00_u03b8_54_, lean_object* v_p_55_, lean_object* v_i_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_attnTok(v_S_50_, v_d_51_, v_x_52_, v_n_53_, v_00_u03b8_54_, v_p_55_, v_i_56_);
lean_dec(v_n_53_);
lean_dec(v_S_50_);
return v_res_57_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AttnLaw(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AttentionAdam(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AttnLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
