// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.HalfStack
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.TrainedStack.TfNet public import TensorEngine.Proofs.TrainedDeep.ThmHalf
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
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__0(lean_object* v_X_1_, lean_object* v_i_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_apply_2(v_X_1_, v_i_2_, v_a_3_);
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__1(lean_object* v_X_7_, lean_object* v_n_8_, lean_object* v_i_9_){
_start:
{
lean_object* v___f_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___f_10_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__0), 3, 2);
lean_closure_set(v___f_10_, 0, v_X_7_);
lean_closure_set(v___f_10_, 1, v_i_9_);
v___x_11_ = l_List_finRange(v_n_8_);
v___x_12_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_11_, v___f_10_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro(lean_object* v_T_13_, lean_object* v_n_14_, lean_object* v_X_15_){
_start:
{
lean_object* v___f_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___f_16_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_fro___lam__1), 3, 2);
lean_closure_set(v___f_16_, 0, v_X_15_);
lean_closure_set(v___f_16_, 1, v_n_14_);
v___x_17_ = l_List_finRange(v_T_13_);
v___x_18_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_17_, v___f_16_);
return v___x_18_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_TfNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ThmHalf(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_HalfStack(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_TfNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ThmHalf(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
