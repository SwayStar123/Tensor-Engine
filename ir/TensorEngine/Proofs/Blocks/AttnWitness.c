// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.AttnWitness
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AttentionLimit.Softmax public import TensorEngine.Proofs.Blocks.Iid public import TensorEngine.Proofs.Blocks.PLx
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(3u);
v___x_5_ = lean_unsigned_to_nat(1u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2(void){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lean_unsigned_to_nat(3u);
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = lean_nat_mod(v___x_8_, v___x_7_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat(lean_object* v_k_10_){
_start:
{
lean_object* v___x_11_; uint8_t v___x_12_; 
v___x_11_ = lean_unsigned_to_nat(2u);
v___x_12_ = lean_nat_dec_lt(v_k_10_, v___x_11_);
if (v___x_12_ == 0)
{
lean_object* v___x_13_; uint8_t v___x_14_; 
v___x_13_ = lean_unsigned_to_nat(4u);
v___x_14_ = lean_nat_dec_lt(v_k_10_, v___x_13_);
if (v___x_14_ == 0)
{
lean_object* v___x_15_; 
v___x_15_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0, &lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__0);
return v___x_15_;
}
else
{
lean_object* v___x_16_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1, &lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__1);
return v___x_16_;
}
}
else
{
lean_object* v___x_17_; 
v___x_17_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2, &lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2_once, _init_lp_TensorEngine_TensorEngine_Blocks_attnWitMat___closed__2);
return v___x_17_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnWitMat___boxed(lean_object* v_k_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Blocks_attnWitMat(v_k_18_);
lean_dec(v_k_18_);
return v_res_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0(void){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_20_ = lean_unsigned_to_nat(6u);
v___x_21_ = lean_unsigned_to_nat(1u);
v___x_22_ = lean_nat_mod(v___x_21_, v___x_20_);
return v___x_22_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1(void){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_23_ = lean_unsigned_to_nat(6u);
v___x_24_ = lean_unsigned_to_nat(2u);
v___x_25_ = lean_nat_mod(v___x_24_, v___x_23_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(lean_object* v_t_26_, lean_object* v_c_27_){
_start:
{
lean_object* v___x_33_; uint8_t v___x_34_; 
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__0);
v___x_34_ = lean_nat_dec_eq(v_t_26_, v___x_33_);
if (v___x_34_ == 0)
{
lean_object* v___x_35_; uint8_t v___x_36_; 
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1, &lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___closed__1);
v___x_36_ = lean_nat_dec_eq(v_t_26_, v___x_35_);
if (v___x_36_ == 0)
{
lean_object* v___x_37_; 
v___x_37_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_37_;
}
else
{
goto v___jp_28_;
}
}
else
{
goto v___jp_28_;
}
v___jp_28_:
{
lean_object* v___x_29_; uint8_t v___x_30_; 
v___x_29_ = lean_unsigned_to_nat(0u);
v___x_30_ = lean_nat_dec_eq(v_c_27_, v___x_29_);
if (v___x_30_ == 0)
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_31_;
}
else
{
lean_object* v___x_32_; 
v___x_32_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg___boxed(lean_object* v_t_38_, lean_object* v_c_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(v_t_38_, v_c_39_);
lean_dec(v_c_39_);
lean_dec(v_t_38_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0(lean_object* v_dh_41_, lean_object* v_hdh_42_, lean_object* v_t_43_, lean_object* v_c_44_){
_start:
{
lean_object* v___x_45_; 
v___x_45_ = lp_TensorEngine_TensorEngine_Blocks_attnR0___redArg(v_t_43_, v_c_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_attnR0___boxed(lean_object* v_dh_46_, lean_object* v_hdh_47_, lean_object* v_t_48_, lean_object* v_c_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine_TensorEngine_Blocks_attnR0(v_dh_46_, v_hdh_47_, v_t_48_, v_c_49_);
lean_dec(v_c_49_);
lean_dec(v_t_48_);
lean_dec(v_dh_46_);
return v_res_50_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Softmax(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Iid(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Softmax(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Iid(builtin);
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
