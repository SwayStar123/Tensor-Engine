// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.Split
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Transpose.ResampleT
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__0(lean_object* v_snd_1_, lean_object* v_u_2_, lean_object* v_w0_3_, lean_object* v_W_4_, lean_object* v_l_5_){
_start:
{
lean_object* v_fst_6_; lean_object* v_snd_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_18_; 
v_fst_6_ = lean_ctor_get(v_snd_1_, 0);
v_snd_7_ = lean_ctor_get(v_snd_1_, 1);
v_isSharedCheck_18_ = !lean_is_exclusive(v_snd_1_);
if (v_isSharedCheck_18_ == 0)
{
v___x_9_ = v_snd_1_;
v_isShared_10_ = v_isSharedCheck_18_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_snd_7_);
lean_inc(v_fst_6_);
lean_dec(v_snd_1_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_18_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___x_11_; lean_object* v___x_13_; 
lean_inc(v_l_5_);
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_projPerp___redArg(v_u_2_, v_fst_6_, v_l_5_);
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 0, v_l_5_);
v___x_13_ = v___x_9_;
goto v_reusejp_12_;
}
else
{
lean_object* v_reuseFailAlloc_17_; 
v_reuseFailAlloc_17_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_17_, 0, v_l_5_);
lean_ctor_set(v_reuseFailAlloc_17_, 1, v_snd_7_);
v___x_13_ = v_reuseFailAlloc_17_;
goto v_reusejp_12_;
}
v_reusejp_12_:
{
lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___f_16_; 
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v_w0_3_);
lean_ctor_set(v___x_14_, 1, v___x_13_);
v___x_15_ = lean_apply_1(v_W_4_, v___x_14_);
v___f_16_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_16_, 0, v___x_11_);
lean_closure_set(v___f_16_, 1, v___x_15_);
return v___f_16_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__1(lean_object* v_w0_19_, lean_object* v_u_20_, lean_object* v_n_21_, lean_object* v_W_22_, lean_object* v_c_23_){
_start:
{
lean_object* v_fst_24_; lean_object* v_snd_25_; uint8_t v___x_26_; 
v_fst_24_ = lean_ctor_get(v_c_23_, 0);
v_snd_25_ = lean_ctor_get(v_c_23_, 1);
v___x_26_ = lean_nat_dec_eq(v_fst_24_, v_w0_19_);
if (v___x_26_ == 0)
{
lean_object* v___x_27_; 
lean_dec(v_n_21_);
lean_dec(v_u_20_);
lean_dec(v_w0_19_);
v___x_27_ = lean_apply_1(v_W_22_, v_c_23_);
return v___x_27_;
}
else
{
lean_object* v___f_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
lean_inc(v_snd_25_);
lean_dec_ref(v_c_23_);
v___f_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__0), 5, 4);
lean_closure_set(v___f_28_, 0, v_snd_25_);
lean_closure_set(v___f_28_, 1, v_u_20_);
lean_closure_set(v___f_28_, 2, v_w0_19_);
lean_closure_set(v___f_28_, 3, v_W_22_);
v___x_29_ = l_List_finRange(v_n_21_);
v___x_30_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_29_, v___f_28_);
return v___x_30_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___redArg(lean_object* v_n_31_, lean_object* v_w0_32_, lean_object* v_u_33_){
_start:
{
lean_object* v___f_34_; 
v___f_34_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__1), 5, 3);
lean_closure_set(v___f_34_, 0, v_w0_32_);
lean_closure_set(v___f_34_, 1, v_u_33_);
lean_closure_set(v___f_34_, 2, v_n_31_);
return v___f_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT(lean_object* v_M_35_, lean_object* v_n_36_, lean_object* v_w0_37_, lean_object* v_u_38_){
_start:
{
lean_object* v___f_39_; 
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_restMapT___redArg___lam__1), 5, 3);
lean_closure_set(v___f_39_, 0, v_w0_37_);
lean_closure_set(v___f_39_, 1, v_u_38_);
lean_closure_set(v___f_39_, 2, v_n_36_);
return v___f_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_restMapT___boxed(lean_object* v_M_40_, lean_object* v_n_41_, lean_object* v_w0_42_, lean_object* v_u_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Programs_restMapT(v_M_40_, v_n_41_, v_w0_42_, v_u_43_);
lean_dec(v_M_40_);
return v_res_44_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleT(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Split(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleT(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
