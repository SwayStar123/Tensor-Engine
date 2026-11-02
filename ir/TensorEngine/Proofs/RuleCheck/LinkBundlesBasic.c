// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LinkBundlesBasic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleCheck.ConcreteDeepBasic public import TensorEngine.Proofs.RuleCheck.Link5Basic public import TensorEngine.Proofs.RuleCheck.Link7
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(3u);
v___x_5_ = lean_unsigned_to_nat(0u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2(void){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lean_unsigned_to_nat(3u);
v___x_8_ = lean_unsigned_to_nat(1u);
v___x_9_ = lean_nat_mod(v___x_8_, v___x_7_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg(lean_object* v_DX_10_, lean_object* v_x_11_, lean_object* v_N_12_, lean_object* v_a_13_, lean_object* v_a_14_){
_start:
{
lean_object* v___x_15_; uint8_t v___x_16_; 
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0, &lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__0);
v___x_16_ = lean_nat_dec_eq(v_x_11_, v___x_15_);
if (v___x_16_ == 0)
{
lean_object* v___x_17_; 
lean_dec(v_a_14_);
lean_dec(v_a_13_);
lean_dec(v_N_12_);
lean_dec(v_DX_10_);
v___x_17_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_17_;
}
else
{
lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___f_22_; lean_object* v___x_23_; lean_object* v___f_24_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1, &lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__1);
lean_inc_n(v_DX_10_, 2);
lean_inc_n(v_a_14_, 2);
lean_inc_n(v_a_13_, 2);
lean_inc_n(v_N_12_, 2);
v___x_19_ = lean_apply_4(v_DX_10_, v___x_18_, v_N_12_, v_a_13_, v_a_14_);
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2, &lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___closed__2);
v___x_21_ = lean_apply_4(v_DX_10_, v___x_20_, v_N_12_, v_a_13_, v_a_14_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v___x_19_);
lean_closure_set(v___f_22_, 1, v___x_21_);
v___x_23_ = lean_apply_4(v_DX_10_, v___x_15_, v_N_12_, v_a_13_, v_a_14_);
v___f_24_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_24_, 0, v___f_22_);
lean_closure_set(v___f_24_, 1, v___x_23_);
return v___f_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___redArg___boxed(lean_object* v_DX_25_, lean_object* v_x_26_, lean_object* v_N_27_, lean_object* v_a_28_, lean_object* v_a_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Rules_streamChg___redArg(v_DX_25_, v_x_26_, v_N_27_, v_a_28_, v_a_29_);
lean_dec(v_x_26_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg(lean_object* v_00_u03a9_31_, lean_object* v_n_32_, lean_object* v_DX_33_, lean_object* v_x_34_, lean_object* v_N_35_, lean_object* v_a_36_, lean_object* v_a_37_){
_start:
{
lean_object* v___x_38_; 
v___x_38_ = lp_TensorEngine_TensorEngine_Rules_streamChg___redArg(v_DX_33_, v_x_34_, v_N_35_, v_a_36_, v_a_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_streamChg___boxed(lean_object* v_00_u03a9_39_, lean_object* v_n_40_, lean_object* v_DX_41_, lean_object* v_x_42_, lean_object* v_N_43_, lean_object* v_a_44_, lean_object* v_a_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine_TensorEngine_Rules_streamChg(v_00_u03a9_39_, v_n_40_, v_DX_41_, v_x_42_, v_N_43_, v_a_44_, v_a_45_);
lean_dec(v_x_42_);
lean_dec_ref(v_n_40_);
return v_res_46_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteDeepBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundlesBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteDeepBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
