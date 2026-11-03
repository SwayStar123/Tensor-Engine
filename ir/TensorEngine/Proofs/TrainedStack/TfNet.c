// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.TfNet
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.TrainedStack.AttnNet public import TensorEngine.Proofs.TrainedStack.MlpSub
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg___redArg(lean_object* v_Mt_1_, lean_object* v_N_2_, lean_object* v_l_3_){
_start:
{
lean_object* v_Wu_4_; lean_object* v_Wd_5_; lean_object* v_eps_6_; lean_object* v___x_7_; lean_object* v_kf_8_; lean_object* v___x_9_; lean_object* v_kf_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v_Wu_4_ = lean_ctor_get(v_Mt_1_, 2);
lean_inc_ref(v_Wu_4_);
v_Wd_5_ = lean_ctor_get(v_Mt_1_, 3);
lean_inc_ref(v_Wd_5_);
v_eps_6_ = lean_ctor_get(v_Mt_1_, 7);
lean_inc(v_eps_6_);
lean_dec_ref(v_Mt_1_);
lean_inc(v_l_3_);
v___x_7_ = lean_apply_1(v_Wu_4_, v_l_3_);
v_kf_8_ = lean_ctor_get(v___x_7_, 0);
lean_inc(v_kf_8_);
lean_dec_ref(v___x_7_);
v___x_9_ = lean_apply_1(v_Wd_5_, v_l_3_);
v_kf_10_ = lean_ctor_get(v___x_9_, 0);
lean_inc(v_kf_10_);
lean_dec_ref(v___x_9_);
lean_inc(v_N_2_);
v___x_11_ = lean_apply_1(v_kf_8_, v_N_2_);
v___x_12_ = lean_apply_1(v_kf_10_, v_N_2_);
v___x_13_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_13_, 0, v_eps_6_);
lean_ctor_set(v___x_13_, 1, v___x_11_);
lean_ctor_set(v___x_13_, 2, v___x_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg(lean_object* v_00_u03a9_14_, lean_object* v_d0_15_, lean_object* v_n_16_, lean_object* v_m_17_, lean_object* v_D_18_, lean_object* v_H_19_, lean_object* v_Mt_20_, lean_object* v_N_21_, lean_object* v_l_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg___redArg(v_Mt_20_, v_N_21_, v_l_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg___boxed(lean_object* v_00_u03a9_24_, lean_object* v_d0_25_, lean_object* v_n_26_, lean_object* v_m_27_, lean_object* v_D_28_, lean_object* v_H_29_, lean_object* v_Mt_30_, lean_object* v_N_31_, lean_object* v_l_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_PNTf_mcfg(v_00_u03a9_24_, v_d0_25_, v_n_26_, v_m_27_, v_D_28_, v_H_29_, v_Mt_30_, v_N_31_, v_l_32_);
lean_dec(v_H_29_);
lean_dec_ref(v_D_28_);
lean_dec_ref(v_m_27_);
lean_dec_ref(v_n_26_);
lean_dec_ref(v_d0_25_);
return v_res_33_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_MlpSub(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_TfNet(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_AttnNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_MlpSub(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
