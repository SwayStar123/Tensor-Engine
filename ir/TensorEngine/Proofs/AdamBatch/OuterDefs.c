// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.OuterDefs
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AdamBatch.IdealPL public import TensorEngine.Proofs.Programs.Adam.OuterDefs public import TensorEngine.Proofs.Programs.InProb.Outer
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
lean_object* lean_nat_add(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iB___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iC(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iC___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg(lean_object* v_B_1_, lean_object* v_s_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_nat_mul(v_s_2_, v_B_1_);
v___x_5_ = lean_nat_add(v___x_4_, v_b_3_);
lean_dec(v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg___boxed(lean_object* v_B_6_, lean_object* v_s_7_, lean_object* v_b_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg(v_B_6_, v_s_7_, v_b_8_);
lean_dec(v_b_8_);
lean_dec(v_s_7_);
lean_dec(v_B_6_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA(lean_object* v_B_10_, lean_object* v_t_11_, lean_object* v_s_12_, lean_object* v_b_13_){
_start:
{
lean_object* v___x_14_; 
v___x_14_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___redArg(v_B_10_, v_s_12_, v_b_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA___boxed(lean_object* v_B_15_, lean_object* v_t_16_, lean_object* v_s_17_, lean_object* v_b_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_iA(v_B_15_, v_t_16_, v_s_17_, v_b_18_);
lean_dec(v_b_18_);
lean_dec(v_s_17_);
lean_dec(v_t_16_);
lean_dec(v_B_15_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iB(lean_object* v_B_20_, lean_object* v_t_21_, lean_object* v_s_22_, lean_object* v_b_23_){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_24_ = lean_nat_mul(v_t_21_, v_B_20_);
v___x_25_ = lean_nat_mul(v_s_22_, v_B_20_);
v___x_26_ = lean_nat_add(v___x_25_, v_b_23_);
lean_dec(v___x_25_);
v___x_27_ = lean_nat_add(v___x_24_, v___x_26_);
lean_dec(v___x_26_);
lean_dec(v___x_24_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iB___boxed(lean_object* v_B_28_, lean_object* v_t_29_, lean_object* v_s_30_, lean_object* v_b_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_iB(v_B_28_, v_t_29_, v_s_30_, v_b_31_);
lean_dec(v_b_31_);
lean_dec(v_s_30_);
lean_dec(v_t_29_);
lean_dec(v_B_28_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iC(lean_object* v_B_33_, lean_object* v_t_34_){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_nat_mul(v_t_34_, v_B_33_);
v___x_36_ = lean_nat_add(v___x_35_, v___x_35_);
lean_dec(v___x_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_iC___boxed(lean_object* v_B_37_, lean_object* v_t_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_iC(v_B_37_, v_t_38_);
lean_dec(v_t_38_);
lean_dec(v_B_37_);
return v_res_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_IdealPL(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Outer(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_OuterDefs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_IdealPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Outer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
