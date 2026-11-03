// Lean compiler output
// Module: TensorEngine.Proofs.RatesGeneral.Witness
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RatesGeneral.Defs public import TensorEngine.Proofs.Programs.General.X.MCalc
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mod(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wMat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_wTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wSig(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wSig___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPsi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPsi___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(1u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wMat(lean_object* v_x_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0, &lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesGen_wMat___closed__0);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wMat___boxed(lean_object* v_x_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_RatesGen_wMat(v_x_6_);
lean_dec(v_x_6_);
return v_res_7_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_RatesGen_wTr(lean_object* v_k_8_){
_start:
{
lean_object* v___x_9_; uint8_t v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(1u);
v___x_10_ = lean_nat_dec_eq(v_k_8_, v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wTr___boxed(lean_object* v_k_11_){
_start:
{
uint8_t v_res_12_; lean_object* v_r_13_; 
v_res_12_ = lp_TensorEngine_TensorEngine_RatesGen_wTr(v_k_11_);
lean_dec(v_k_11_);
v_r_13_ = lean_box(v_res_12_);
return v_r_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wSig(lean_object* v_x_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wSig___boxed(lean_object* v_x_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_RatesGen_wSig(v_x_16_);
lean_dec(v_x_16_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg(lean_object* v_k_18_, lean_object* v_u_19_){
_start:
{
lean_object* v___x_20_; uint8_t v___x_21_; 
v___x_20_ = lean_unsigned_to_nat(2u);
v___x_21_ = lean_nat_dec_eq(v_k_18_, v___x_20_);
if (v___x_21_ == 0)
{
lean_object* v___x_22_; 
lean_dec(v_u_19_);
v___x_22_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_22_;
}
else
{
lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_23_ = lean_unsigned_to_nat(1u);
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_18_, v_u_19_, v___x_23_);
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg___boxed(lean_object* v_k_25_, lean_object* v_u_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg(v_k_25_, v_u_26_);
lean_dec(v_k_25_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi(lean_object* v_k_28_, lean_object* v_x_29_, lean_object* v_u_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_TensorEngine_RatesGen_wPhi___redArg(v_k_28_, v_u_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPhi___boxed(lean_object* v_k_32_, lean_object* v_x_33_, lean_object* v_u_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_RatesGen_wPhi(v_k_32_, v_x_33_, v_u_34_);
lean_dec(v_x_33_);
lean_dec(v_k_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPsi(lean_object* v_x_36_, lean_object* v_x_37_, lean_object* v_x_38_){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_wPsi___boxed(lean_object* v_x_40_, lean_object* v_x_41_, lean_object* v_x_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_RatesGen_wPsi(v_x_40_, v_x_41_, v_x_42_);
lean_dec(v_x_42_);
lean_dec(v_x_41_);
lean_dec(v_x_40_);
return v_res_43_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_Witness(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
