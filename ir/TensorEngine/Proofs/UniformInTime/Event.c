// Lean compiler output
// Module: TensorEngine.Proofs.UniformInTime.Event
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Stability.OpNorm public import TensorEngine.Proofs.UniformInTime.Gaussian public import TensorEngine.Proofs.UniformInTime.Law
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
lean_object* l_Sum_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Sum_elim___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed___redArg(lean_object* v_p_1_, lean_object* v_a_2_){
_start:
{
lean_object* v_snd_3_; lean_object* v_fst_4_; lean_object* v_fst_5_; lean_object* v_snd_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
v_snd_3_ = lean_ctor_get(v_p_1_, 1);
lean_inc(v_snd_3_);
v_fst_4_ = lean_ctor_get(v_p_1_, 0);
lean_inc(v_fst_4_);
lean_dec_ref(v_p_1_);
v_fst_5_ = lean_ctor_get(v_snd_3_, 0);
lean_inc(v_fst_5_);
v_snd_6_ = lean_ctor_get(v_snd_3_, 1);
lean_inc(v_snd_6_);
lean_dec(v_snd_3_);
v___x_7_ = lean_alloc_closure((void*)(l_Sum_elim), 6, 5);
lean_closure_set(v___x_7_, 0, lean_box(0));
lean_closure_set(v___x_7_, 1, lean_box(0));
lean_closure_set(v___x_7_, 2, lean_box(0));
lean_closure_set(v___x_7_, 3, v_fst_5_);
lean_closure_set(v___x_7_, 4, v_snd_6_);
v___x_8_ = l_Sum_elim___redArg(v_fst_4_, v___x_7_, v_a_2_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed(lean_object* v_n_9_, lean_object* v_p_10_, lean_object* v_a_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed___redArg(v_p_10_, v_a_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed___boxed(lean_object* v_n_13_, lean_object* v_p_14_, lean_object* v_a_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_samplesSeed(v_n_13_, v_p_14_, v_a_15_);
lean_dec(v_n_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__0(lean_object* v_i_17_, lean_object* v_W_18_, lean_object* v_v_19_, lean_object* v_j_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___f_24_; 
lean_inc(v_j_20_);
v___x_21_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_21_, 0, v_i_17_);
lean_ctor_set(v___x_21_, 1, v_j_20_);
v___x_22_ = lean_apply_1(v_W_18_, v___x_21_);
v___x_23_ = lean_apply_1(v_v_19_, v_j_20_);
v___f_24_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_24_, 0, v___x_22_);
lean_closure_set(v___f_24_, 1, v___x_23_);
return v___f_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__1(lean_object* v_v_25_, lean_object* v_n_26_, lean_object* v_W_27_, lean_object* v_i_28_){
_start:
{
lean_object* v___f_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___f_29_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__0), 4, 3);
lean_closure_set(v___f_29_, 0, v_i_28_);
lean_closure_set(v___f_29_, 1, v_W_27_);
lean_closure_set(v___f_29_, 2, v_v_25_);
v___x_30_ = l_List_finRange(v_n_26_);
v___x_31_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_30_, v___f_29_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows(lean_object* v_n_32_, lean_object* v_v_33_){
_start:
{
lean_object* v___f_34_; 
v___f_34_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_gaussianRows___lam__1), 4, 2);
lean_closure_set(v___f_34_, 0, v_v_33_);
lean_closure_set(v___f_34_, 1, v_n_32_);
return v___f_34_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Law(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Event(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Law(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
