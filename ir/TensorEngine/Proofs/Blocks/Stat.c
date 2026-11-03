// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Stat
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.PLx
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_joint(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_joint___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___redArg(lean_object* v_D_1_, lean_object* v_r_2_, lean_object* v_q_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v_toFun_6_; lean_object* v___x_7_; lean_object* v_fst_8_; lean_object* v_snd_9_; lean_object* v___x_10_; 
v___x_4_ = lp_mathlib_finProdFinEquiv___redArg(v_D_1_);
v___x_5_ = lp_mathlib_Equiv_symm___redArg(v___x_4_);
v_toFun_6_ = lean_ctor_get(v___x_5_, 0);
lean_inc(v_toFun_6_);
lean_dec_ref(v___x_5_);
v___x_7_ = lean_apply_1(v_toFun_6_, v_q_3_);
v_fst_8_ = lean_ctor_get(v___x_7_, 0);
lean_inc(v_fst_8_);
v_snd_9_ = lean_ctor_get(v___x_7_, 1);
lean_inc(v_snd_9_);
lean_dec_ref(v___x_7_);
v___x_10_ = lean_apply_2(v_r_2_, v_fst_8_, v_snd_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat(lean_object* v_D_11_, lean_object* v_K_12_, lean_object* v_r_13_, lean_object* v_q_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Blocks_rowsFlat___redArg(v_D_11_, v_r_13_, v_q_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed(lean_object* v_D_16_, lean_object* v_K_17_, lean_object* v_r_18_, lean_object* v_q_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Blocks_rowsFlat(v_D_16_, v_K_17_, v_r_18_, v_q_19_);
lean_dec(v_K_17_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_joint(lean_object* v_D_21_, lean_object* v_N_22_, lean_object* v_K_23_, lean_object* v_00_u03bd_24_, lean_object* v_r_25_, lean_object* v_a_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; 
v___x_27_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_27_, 0, v_D_21_);
lean_closure_set(v___x_27_, 1, v_K_23_);
lean_closure_set(v___x_27_, 2, v_r_25_);
v___x_28_ = l_Fin_addCases___redArg(v_N_22_, v_00_u03bd_24_, v___x_27_, v_a_26_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_joint___boxed(lean_object* v_D_29_, lean_object* v_N_30_, lean_object* v_K_31_, lean_object* v_00_u03bd_32_, lean_object* v_r_33_, lean_object* v_a_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_joint(v_D_29_, v_N_30_, v_K_31_, v_00_u03bd_32_, v_r_33_, v_a_34_);
lean_dec(v_N_30_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart___redArg(lean_object* v_u_36_, lean_object* v_i_37_){
_start:
{
lean_object* v___x_38_; 
v___x_38_ = lean_apply_1(v_u_36_, v_i_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart(lean_object* v_D_39_, lean_object* v_N_40_, lean_object* v_K_41_, lean_object* v_u_42_, lean_object* v_i_43_){
_start:
{
lean_object* v___x_44_; 
v___x_44_ = lean_apply_1(v_u_42_, v_i_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_momPart___boxed(lean_object* v_D_45_, lean_object* v_N_46_, lean_object* v_K_47_, lean_object* v_u_48_, lean_object* v_i_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine_TensorEngine_Blocks_momPart(v_D_45_, v_N_46_, v_K_47_, v_u_48_, v_i_49_);
lean_dec(v_K_47_);
lean_dec(v_N_46_);
lean_dec(v_D_45_);
return v_res_50_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Stat(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
