// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.GaussScales
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.TrainedAttention.Witness public import TensorEngine.Proofs.TrainedAttention.GaussMeas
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
lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_GaussScales_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_GaussScales_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_GaussScales_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__1_2_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__2_3_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_val_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v___x_7_ = lean_apply_1(v_h__1_2_, v_val_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_GaussScales_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_8_, lean_object* v_x_9_, lean_object* v_h__1_10_, lean_object* v_h__2_11_){
_start:
{
if (lean_obj_tag(v_x_9_) == 0)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_h__1_10_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_11_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_val_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_11_);
v_val_14_ = lean_ctor_get(v_x_9_, 0);
lean_inc(v_val_14_);
lean_dec_ref_known(v_x_9_, 1);
v___x_15_ = lean_apply_1(v_h__1_10_, v_val_14_);
return v___x_15_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0(lean_object* v_e_16_, lean_object* v_x_17_, lean_object* v_N_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lean_apply_1(v_e_16_, v_N_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0___boxed(lean_object* v_e_20_, lean_object* v_x_21_, lean_object* v_N_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0(v_e_20_, v_x_21_, v_N_22_);
lean_dec(v_x_21_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__1(lean_object* v___x_24_, lean_object* v_e_25_, lean_object* v_N_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___f_29_; 
v___x_27_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(v___x_24_);
v___x_28_ = lean_apply_1(v_e_25_, v_N_26_);
v___f_29_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_29_, 0, v___x_27_);
lean_closure_set(v___f_29_, 1, v___x_28_);
return v___f_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg(lean_object* v_e_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; lean_object* v___f_33_; lean_object* v___x_34_; 
lean_inc(v_e_30_);
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_31_, 0, v_e_30_);
v___x_32_ = lean_unsigned_to_nat(2u);
v___f_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg___lam__1), 3, 2);
lean_closure_set(v___f_33_, 0, v___x_32_);
lean_closure_set(v___f_33_, 1, v_e_30_);
v___x_34_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_34_, 0, v___f_31_);
lean_ctor_set(v___x_34_, 1, v___f_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst(lean_object* v_e_35_, lean_object* v_he_36_, lean_object* v_a_37_, lean_object* v_g_38_, lean_object* v_ha_39_, lean_object* v_hg_40_){
_start:
{
lean_object* v___x_41_; 
v___x_41_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___redArg(v_e_35_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst___boxed(lean_object* v_e_42_, lean_object* v_he_43_, lean_object* v_a_44_, lean_object* v_g_45_, lean_object* v_ha_46_, lean_object* v_hg_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_schedConst(v_e_42_, v_he_43_, v_a_44_, v_g_45_, v_ha_46_, v_hg_47_);
lean_dec(v_g_45_);
lean_dec(v_a_44_);
return v_res_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Witness(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussMeas(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussScales(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Witness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussMeas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
