// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcatBasic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.DeltaBasic public import TensorEngine.Proofs.RuleCheck.ForwardBasic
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; 
v___x_1_ = lean_unsigned_to_nat(1u);
v___x_2_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_1_);
return v___x_2_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(2u);
v___x_4_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_3_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1, &lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__1);
v___x_6_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0, &lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__0);
v___x_7_ = l_Rat_div(v___x_6_, v___x_5_);
return v___x_7_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2, &lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2);
v___x_9_ = l_Rat_neg(v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm(lean_object* v_x_10_, lean_object* v_size_11_, lean_object* v_total_12_){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_13_ = lean_box(0);
v___x_14_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_13_, v_x_10_);
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2, &lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__2);
v___x_16_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_15_, v_size_11_);
v___x_17_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_14_, v___x_16_);
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3, &lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_concatTerm___closed__3);
v___x_19_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_18_, v_total_12_);
v___x_20_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_17_, v___x_19_);
return v___x_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_DeltaBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcatBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_DeltaBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
