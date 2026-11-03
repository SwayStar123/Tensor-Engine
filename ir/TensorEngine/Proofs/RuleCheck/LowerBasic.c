// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LowerBasic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Scale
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
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_addOK(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_addOK___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_addOK(lean_object* v_x_1_){
_start:
{
if (lean_obj_tag(v_x_1_) == 1)
{
lean_object* v_tail_2_; 
v_tail_2_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_tail_2_);
if (lean_obj_tag(v_tail_2_) == 1)
{
lean_object* v_head_3_; lean_object* v_head_4_; uint8_t v___x_5_; 
v_head_3_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_head_3_);
lean_dec_ref_known(v_x_1_, 2);
v_head_4_ = lean_ctor_get(v_tail_2_, 0);
lean_inc(v_head_4_);
lean_dec_ref_known(v_tail_2_, 2);
v___x_5_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_head_4_, v_head_3_);
return v___x_5_;
}
else
{
uint8_t v___x_6_; 
lean_dec_ref_known(v_x_1_, 2);
lean_dec(v_tail_2_);
v___x_6_ = 1;
return v___x_6_;
}
}
else
{
uint8_t v___x_7_; 
lean_dec(v_x_1_);
v___x_7_ = 1;
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_addOK___boxed(lean_object* v_x_8_){
_start:
{
uint8_t v_res_9_; lean_object* v_r_10_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Rules_addOK(v_x_8_);
v_r_10_ = lean_box(v_res_9_);
return v_r_10_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Scale(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Scale(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
