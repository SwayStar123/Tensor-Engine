// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeTopK
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.AttnWitness public import TensorEngine.Proofs.Blocks.MoeGroup public import TensorEngine.Proofs.Blocks.SingleUse public import TensorEngine.Proofs.Blocks.TopK public import TensorEngine.Proofs.Programs.NonSmooth.MlpInit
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
lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB___redArg(lean_object* v_D_1_, lean_object* v_k_2_, lean_object* v_e_3_, lean_object* v_v_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
lean_inc(v_k_2_);
lean_inc(v_D_1_);
v___x_5_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_viewB___boxed), 5, 3);
lean_closure_set(v___x_5_, 0, v_D_1_);
lean_closure_set(v___x_5_, 1, v_k_2_);
lean_closure_set(v___x_5_, 2, v_v_4_);
v___x_6_ = lean_unsigned_to_nat(1u);
v___x_7_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_D_1_, v_k_2_, v___x_5_, v___x_6_, v_e_3_);
lean_dec(v_k_2_);
lean_dec(v_D_1_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB(lean_object* v_N_8_, lean_object* v_D_9_, lean_object* v_k_10_, lean_object* v_e_11_, lean_object* v_v_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_TensorEngine_TensorEngine_Blocks_lgB___redArg(v_D_9_, v_k_10_, v_e_11_, v_v_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgB___boxed(lean_object* v_N_14_, lean_object* v_D_15_, lean_object* v_k_16_, lean_object* v_e_17_, lean_object* v_v_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Blocks_lgB(v_N_14_, v_D_15_, v_k_16_, v_e_17_, v_v_18_);
lean_dec(v_N_14_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___redArg___lam__0(lean_object* v_D_20_, lean_object* v_x_21_, lean_object* v_t_22_, lean_object* v_c_23_){
_start:
{
lean_object* v___x_24_; lean_object* v_toFun_25_; lean_object* v___x_27_; uint8_t v_isShared_28_; uint8_t v_isSharedCheck_34_; 
v___x_24_ = lp_mathlib_finProdFinEquiv___redArg(v_D_20_);
v_toFun_25_ = lean_ctor_get(v___x_24_, 0);
v_isSharedCheck_34_ = !lean_is_exclusive(v___x_24_);
if (v_isSharedCheck_34_ == 0)
{
lean_object* v_unused_35_; 
v_unused_35_ = lean_ctor_get(v___x_24_, 1);
lean_dec(v_unused_35_);
v___x_27_ = v___x_24_;
v_isShared_28_ = v_isSharedCheck_34_;
goto v_resetjp_26_;
}
else
{
lean_inc(v_toFun_25_);
lean_dec(v___x_24_);
v___x_27_ = lean_box(0);
v_isShared_28_ = v_isSharedCheck_34_;
goto v_resetjp_26_;
}
v_resetjp_26_:
{
lean_object* v___x_30_; 
if (v_isShared_28_ == 0)
{
lean_ctor_set(v___x_27_, 1, v_c_23_);
lean_ctor_set(v___x_27_, 0, v_t_22_);
v___x_30_ = v___x_27_;
goto v_reusejp_29_;
}
else
{
lean_object* v_reuseFailAlloc_33_; 
v_reuseFailAlloc_33_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_33_, 0, v_t_22_);
lean_ctor_set(v_reuseFailAlloc_33_, 1, v_c_23_);
v___x_30_ = v_reuseFailAlloc_33_;
goto v_reusejp_29_;
}
v_reusejp_29_:
{
lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_31_ = lean_apply_1(v_toFun_25_, v___x_30_);
v___x_32_ = lean_apply_1(v_x_21_, v___x_31_);
return v___x_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___redArg(lean_object* v_D_36_, lean_object* v_e_37_, lean_object* v_x_38_){
_start:
{
lean_object* v___f_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
lean_inc(v_D_36_);
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_lgT___redArg___lam__0), 4, 2);
lean_closure_set(v___f_39_, 0, v_D_36_);
lean_closure_set(v___f_39_, 1, v_x_38_);
v___x_40_ = lean_unsigned_to_nat(4u);
v___x_41_ = lean_unsigned_to_nat(1u);
v___x_42_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_D_36_, v___x_40_, v___f_39_, v___x_41_, v_e_37_);
lean_dec(v_D_36_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT(lean_object* v_N_43_, lean_object* v_D_44_, lean_object* v_e_45_, lean_object* v_x_46_){
_start:
{
lean_object* v___x_47_; 
v___x_47_ = lp_TensorEngine_TensorEngine_Blocks_lgT___redArg(v_D_44_, v_e_45_, v_x_46_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_lgT___boxed(lean_object* v_N_48_, lean_object* v_D_49_, lean_object* v_e_50_, lean_object* v_x_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Blocks_lgT(v_N_48_, v_D_49_, v_e_50_, v_x_51_);
lean_dec(v_N_48_);
return v_res_52_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeGroup(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_SingleUse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTopK(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeGroup(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_SingleUse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
