// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.ReluNull
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.NormAdam.LimOut public import TensorEngine.Proofs.NormAdam.ReluPiv public import TensorEngine.Proofs.Programs.Adam.Meas public import TensorEngine.Proofs.Programs.Adam.Traj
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
lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gainCfg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gainCfg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gainCfg(lean_object* v_c_1_){
_start:
{
lean_object* v_toCfg_2_; lean_object* v___x_3_; lean_object* v_act_4_; lean_object* v_dact_5_; lean_object* v_dl_6_; lean_object* v_00_u03b2_u2081_7_; lean_object* v_00_u03b2_u2082_8_; lean_object* v_00_u03b5_9_; lean_object* v___x_11_; uint8_t v_isShared_12_; uint8_t v_isSharedCheck_17_; 
v_toCfg_2_ = lean_ctor_get(v_c_1_, 0);
v___x_3_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(v_toCfg_2_);
v_act_4_ = lean_ctor_get(v___x_3_, 0);
v_dact_5_ = lean_ctor_get(v___x_3_, 1);
v_dl_6_ = lean_ctor_get(v___x_3_, 2);
v_00_u03b2_u2081_7_ = lean_ctor_get(v___x_3_, 4);
v_00_u03b2_u2082_8_ = lean_ctor_get(v___x_3_, 5);
v_00_u03b5_9_ = lean_ctor_get(v___x_3_, 6);
v_isSharedCheck_17_ = !lean_is_exclusive(v___x_3_);
if (v_isSharedCheck_17_ == 0)
{
lean_object* v_unused_18_; 
v_unused_18_ = lean_ctor_get(v___x_3_, 3);
lean_dec(v_unused_18_);
v___x_11_ = v___x_3_;
v_isShared_12_ = v_isSharedCheck_17_;
goto v_resetjp_10_;
}
else
{
lean_inc(v_00_u03b5_9_);
lean_inc(v_00_u03b2_u2082_8_);
lean_inc(v_00_u03b2_u2081_7_);
lean_inc(v_dl_6_);
lean_inc(v_dact_5_);
lean_inc(v_act_4_);
lean_dec(v___x_3_);
v___x_11_ = lean_box(0);
v_isShared_12_ = v_isSharedCheck_17_;
goto v_resetjp_10_;
}
v_resetjp_10_:
{
lean_object* v_00_u03b7G_13_; lean_object* v___x_15_; 
v_00_u03b7G_13_ = lean_ctor_get(v_toCfg_2_, 9);
lean_inc(v_00_u03b7G_13_);
if (v_isShared_12_ == 0)
{
lean_ctor_set(v___x_11_, 3, v_00_u03b7G_13_);
v___x_15_ = v___x_11_;
goto v_reusejp_14_;
}
else
{
lean_object* v_reuseFailAlloc_16_; 
v_reuseFailAlloc_16_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_16_, 0, v_act_4_);
lean_ctor_set(v_reuseFailAlloc_16_, 1, v_dact_5_);
lean_ctor_set(v_reuseFailAlloc_16_, 2, v_dl_6_);
lean_ctor_set(v_reuseFailAlloc_16_, 3, v_00_u03b7G_13_);
lean_ctor_set(v_reuseFailAlloc_16_, 4, v_00_u03b2_u2081_7_);
lean_ctor_set(v_reuseFailAlloc_16_, 5, v_00_u03b2_u2082_8_);
lean_ctor_set(v_reuseFailAlloc_16_, 6, v_00_u03b5_9_);
v___x_15_ = v_reuseFailAlloc_16_;
goto v_reusejp_14_;
}
v_reusejp_14_:
{
return v___x_15_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gainCfg___boxed(lean_object* v_c_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gainCfg(v_c_19_);
lean_dec_ref(v_c_19_);
return v_res_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_LimOut(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_ReluPiv(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Meas(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Traj(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_ReluNull(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_LimOut(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_ReluPiv(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Meas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Traj(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
