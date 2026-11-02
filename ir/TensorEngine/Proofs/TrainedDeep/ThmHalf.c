// Lean compiler output
// Module: TensorEngine.Proofs.TrainedDeep.ThmHalf
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedDeep.Meas public import TensorEngine.Proofs.TrainedDeep.ThmOne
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_2_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__1);
v___x_5_ = l_Rat_neg(v___x_4_);
return v___x_5_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_6_ = lean_unsigned_to_nat(2u);
v___x_7_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_6_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__3);
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2);
v___x_10_ = l_Rat_div(v___x_9_, v___x_8_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5(void){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__4);
v___x_12_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__0));
v___x_13_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
lean_ctor_set(v___x_13_, 1, v___x_11_);
return v___x_13_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7(void){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__2);
v___x_16_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__6));
v___x_17_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_17_, 0, v___x_16_);
lean_ctor_set(v___x_17_, 1, v___x_15_);
return v___x_17_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8(void){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_18_ = lean_box(0);
v___x_19_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__7);
v___x_20_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_20_, 0, v___x_19_);
lean_ctor_set(v___x_20_, 1, v___x_18_);
return v___x_20_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__8);
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__5);
v___x_23_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_23_, 0, v___x_22_);
lean_ctor_set(v___x_23_, 1, v___x_21_);
return v___x_23_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf(void){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9, &lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf___closed__9);
return v___x_24_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Meas(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ThmOne(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ThmHalf(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_Meas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedDeep_ThmOne(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf = _init_lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_muHalf);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
