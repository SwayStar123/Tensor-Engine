// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.ReluOneStep
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.BatchLimit.ReluKinksOK public import TensorEngine.Proofs.BatchLimit.ReluNecessity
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv___redArg(lean_object* v_c_1_, lean_object* v_b_2_, lean_object* v_j_3_){
_start:
{
lean_object* v_d_4_; lean_object* v_X_5_; uint8_t v___x_6_; 
v_d_4_ = lean_ctor_get(v_c_1_, 0);
lean_inc(v_d_4_);
v_X_5_ = lean_ctor_get(v_c_1_, 4);
lean_inc(v_X_5_);
lean_dec_ref(v_c_1_);
v___x_6_ = lean_nat_dec_lt(v_j_3_, v_d_4_);
lean_dec(v_d_4_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_X_5_);
lean_dec(v_j_3_);
lean_dec(v_b_2_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_2(v_X_5_, v_b_2_, v_j_3_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv(lean_object* v_c_9_, lean_object* v_a_10_, lean_object* v_b_11_, lean_object* v_j_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv___redArg(v_c_9_, v_b_11_, v_j_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv___boxed(lean_object* v_c_14_, lean_object* v_a_15_, lean_object* v_b_16_, lean_object* v_j_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine___private_TensorEngine_Proofs_BatchLimit_ReluOneStep_0__TensorEngine_BatchLimit_Cfg_Xv(v_c_14_, v_a_15_, v_b_16_, v_j_17_);
lean_dec(v_a_15_);
return v_res_18_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluKinksOK(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluNecessity(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluOneStep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluKinksOK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluNecessity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
