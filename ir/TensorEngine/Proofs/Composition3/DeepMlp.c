// Lean compiler output
// Module: TensorEngine.Proofs.Composition3.DeepMlp
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Data.Finset.Basic public import Mathlib.MeasureTheory.Measure.MeasureSpaceDef public import Mathlib.Basic.Real.Basic public import Mathlib.Tactic.Ring public import Mathlib.Tactic.Linarith public import Mathlib.Tactic.Positivity public import Mathlib.Tactic.FunProp public import Mathlib.Tactic.NormNum public import TensorEngine.Proofs.Composition3.Layer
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
lean_object* lp_mathlib_MeasurableSpace_instCompleteLattice(lean_object*);
lean_object* lp_mathlib_CompleteLattice_toConditionallyCompleteLattice___redArg(lean_object*);
lean_object* lp_mathlib_ConditionallyCompleteLattice_toConditionallyCompletePartialOrder___redArg(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0(void){
_start:
{
lean_object* v___x_1_; 
v___x_1_ = lp_mathlib_MeasurableSpace_instCompleteLattice(lean_box(0));
return v___x_1_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0, &lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0_once, _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__0);
v___x_3_ = lp_mathlib_CompleteLattice_toConditionallyCompleteLattice___redArg(v___x_2_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1, &lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1_once, _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__1);
v___x_5_ = lp_mathlib_ConditionallyCompleteLattice_toConditionallyCompletePartialOrder___redArg(v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma(lean_object* v_00_u03a9_6_, lean_object* v_00_u03b2_7_, lean_object* v_m_u03b2_8_, lean_object* v_W_9_, lean_object* v_l_10_){
_start:
{
lean_object* v___x_11_; lean_object* v_toConditionallyCompletePartialOrderSup_12_; lean_object* v_toSupSet_13_; lean_object* v___x_14_; 
v___x_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2, &lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2_once, _init_lp_TensorEngine_TensorEngine_Comp3_pastSigma___closed__2);
v_toConditionallyCompletePartialOrderSup_12_ = lean_ctor_get(v___x_11_, 0);
v_toSupSet_13_ = lean_ctor_get(v_toConditionallyCompletePartialOrderSup_12_, 1);
lean_inc(v_toSupSet_13_);
v___x_14_ = lean_apply_1(v_toSupSet_13_, lean_box(0));
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_pastSigma___boxed(lean_object* v_00_u03a9_15_, lean_object* v_00_u03b2_16_, lean_object* v_m_u03b2_17_, lean_object* v_W_18_, lean_object* v_l_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Comp3_pastSigma(v_00_u03a9_15_, v_00_u03b2_16_, v_m_u03b2_17_, v_W_18_, v_l_19_);
lean_dec(v_l_19_);
lean_dec(v_W_18_);
lean_dec_ref(v_m_u03b2_17_);
return v_res_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Finset_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Ring(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Linarith(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Positivity(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_FunProp(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_NormNum(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_Layer(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_DeepMlp(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Data_Finset_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Ring(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Linarith(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Positivity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_FunProp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_NormNum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition3_Layer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
