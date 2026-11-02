// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.Net
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic public import TensorEngine.Proofs.RuleCheck.LinkNodeBasic public import TensorEngine.Proofs.TrainedDeep.Basic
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg(lean_object* v_v_4_, lean_object* v_c_5_, lean_object* v_a_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___closed__0);
v___x_8_ = lean_nat_dec_eq(v_c_5_, v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; 
lean_dec(v_a_6_);
lean_dec(v_v_4_);
v___x_9_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_9_;
}
else
{
lean_object* v___x_10_; 
v___x_10_ = lean_apply_1(v_v_4_, v_a_6_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg___boxed(lean_object* v_v_11_, lean_object* v_c_12_, lean_object* v_a_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg(v_v_11_, v_c_12_, v_a_13_);
lean_dec(v_c_12_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp(lean_object* v_n_15_, lean_object* v_v_16_, lean_object* v_c_17_, lean_object* v_a_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___redArg(v_v_16_, v_c_17_, v_a_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp___boxed(lean_object* v_n_20_, lean_object* v_v_21_, lean_object* v_c_22_, lean_object* v_a_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_inProp(v_n_20_, v_v_21_, v_c_22_, v_a_23_);
lean_dec(v_c_22_);
lean_dec(v_n_20_);
return v_res_24_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Net(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
