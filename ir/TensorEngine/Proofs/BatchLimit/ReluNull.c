// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.ReluNull
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.BatchLimit.ReluStab public import TensorEngine.Proofs.BatchLimit.ReluRow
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
lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat___boxed(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr___boxed(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_cls___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir___redArg(lean_object* v_c_1_, lean_object* v_w_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; uint8_t v___x_10_; 
lean_inc_ref_n(v_c_1_, 2);
v___x_4_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat___boxed), 2, 1);
lean_closure_set(v___x_4_, 0, v_c_1_);
v___x_5_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr___boxed), 2, 1);
lean_closure_set(v___x_5_, 0, v_c_1_);
lean_inc(v_j_3_);
lean_inc_ref(v___x_5_);
lean_inc_ref(v___x_4_);
v___x_6_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v___x_4_, v___x_5_, v_j_3_);
v___x_7_ = lean_unsigned_to_nat(0u);
v___x_8_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx(v_c_1_, v___x_7_);
lean_dec_ref(v_c_1_);
v___x_9_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v___x_4_, v___x_5_, v___x_8_);
v___x_10_ = lean_nat_dec_eq(v___x_6_, v___x_9_);
lean_dec(v___x_9_);
lean_dec(v___x_6_);
if (v___x_10_ == 0)
{
lean_object* v___x_11_; 
lean_dec(v_j_3_);
lean_dec(v_w_2_);
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_11_;
}
else
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_1(v_w_2_, v_j_3_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir(lean_object* v_c_13_, lean_object* v_w_14_, lean_object* v_a_15_, lean_object* v_j_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir___redArg(v_c_13_, v_w_14_, v_j_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir___boxed(lean_object* v_c_18_, lean_object* v_w_19_, lean_object* v_a_20_, lean_object* v_j_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fwdDir(v_c_18_, v_w_19_, v_a_20_, v_j_21_);
lean_dec(v_a_20_);
return v_res_22_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluStab(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluRow(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluNull(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluStab(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluRow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
