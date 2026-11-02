// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.PairStack
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.TrainedStack.SubStack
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
lean_object* lean_nat_shiftr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg(lean_object* v_X_1_, lean_object* v_Y_2_, lean_object* v_l_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; uint8_t v___x_7_; 
v___x_4_ = lean_unsigned_to_nat(2u);
v___x_5_ = lean_nat_mod(v_l_3_, v___x_4_);
v___x_6_ = lean_unsigned_to_nat(0u);
v___x_7_ = lean_nat_dec_eq(v___x_5_, v___x_6_);
lean_dec(v___x_5_);
if (v___x_7_ == 0)
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
lean_dec_ref(v_X_1_);
v___x_8_ = lean_unsigned_to_nat(1u);
v___x_9_ = lean_nat_shiftr(v_l_3_, v___x_8_);
v___x_10_ = lean_apply_1(v_Y_2_, v___x_9_);
return v___x_10_;
}
else
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec_ref(v_Y_2_);
v___x_11_ = lean_unsigned_to_nat(1u);
v___x_12_ = lean_nat_shiftr(v_l_3_, v___x_11_);
v___x_13_ = lean_apply_1(v_X_1_, v___x_12_);
return v___x_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg___boxed(lean_object* v_X_14_, lean_object* v_Y_15_, lean_object* v_l_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg(v_X_14_, v_Y_15_, v_l_16_);
lean_dec(v_l_16_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt(lean_object* v_T_18_, lean_object* v_n_19_, lean_object* v_X_20_, lean_object* v_Y_21_, lean_object* v_l_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___redArg(v_X_20_, v_Y_21_, v_l_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt___boxed(lean_object* v_T_24_, lean_object* v_n_25_, lean_object* v_X_26_, lean_object* v_Y_27_, lean_object* v_l_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_alt(v_T_24_, v_n_25_, v_X_26_, v_Y_27_, v_l_28_);
lean_dec(v_l_28_);
lean_dec(v_n_25_);
lean_dec(v_T_24_);
return v_res_29_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_SubStack(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_PairStack(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_SubStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
