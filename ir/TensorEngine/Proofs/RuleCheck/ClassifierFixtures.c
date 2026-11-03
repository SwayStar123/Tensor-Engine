// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ClassifierFixtures
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.AddForward public import TensorEngine.Rules.Gains public import TensorEngine.Proofs.TrainedDeep.ModelBasic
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_classifier__build__used;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_classifier__build__unused;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_classifier__build__used(void){
_start:
{
lean_object* v___x_1_; 
v___x_1_ = lean_unsigned_to_nat(10u);
return v___x_1_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_classifier__build__unused(void){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(10u);
return v___x_2_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AddForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gains(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ClassifierFixtures(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AddForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Gains(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ModelBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_classifier__build__used = _init_lp_TensorEngine_TensorEngine_Rules_classifier__build__used();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_classifier__build__used);
lp_TensorEngine_TensorEngine_Rules_classifier__build__unused = _init_lp_TensorEngine_TensorEngine_Rules_classifier__build__unused();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_classifier__build__unused);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
