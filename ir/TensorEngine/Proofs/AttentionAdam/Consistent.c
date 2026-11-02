// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.Consistent
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.OuterForms public import TensorEngine.Proofs.Programs.Adam.OuterRec public import TensorEngine.Proofs.Programs.Adam.ThetaCongr public import TensorEngine.Proofs.Programs.Degenerate.FrozenRows public import TensorEngine.Proofs.Programs.Outer.Basic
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_embA(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_embA___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_embA(lean_object* v_S_1_, lean_object* v_t_2_, lean_object* v_a_3_, lean_object* v_k_4_){
_start:
{
lean_object* v___x_5_; uint8_t v___x_6_; 
v___x_5_ = lean_nat_mul(v_t_2_, v_S_1_);
v___x_6_ = lean_nat_dec_lt(v_k_4_, v___x_5_);
lean_dec(v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_k_4_);
lean_dec(v_a_3_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_1(v_a_3_, v_k_4_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_embA___boxed(lean_object* v_S_9_, lean_object* v_t_10_, lean_object* v_a_11_, lean_object* v_k_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_embA(v_S_9_, v_t_10_, v_a_11_, v_k_12_);
lean_dec(v_t_10_);
lean_dec(v_S_9_);
return v_res_13_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OuterForms(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Consistent(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OuterForms(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
