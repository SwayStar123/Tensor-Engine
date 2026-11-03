// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Step2G
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionLimit.Step2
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_xRep(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_xRep___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_GRep(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_GRep___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e03(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e03___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg(lean_object* v_p_1_, lean_object* v_q_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_eq(v_p_1_, v_q_2_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg___boxed(lean_object* v_p_6_, lean_object* v_q_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg(v_p_6_, v_q_7_);
lean_dec(v_q_7_);
lean_dec(v_p_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4(lean_object* v_S_9_, lean_object* v_p_10_, lean_object* v_q_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___redArg(v_p_10_, v_q_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4___boxed(lean_object* v_S_13_, lean_object* v_p_14_, lean_object* v_q_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_00_u03b4(v_S_13_, v_p_14_, v_q_15_);
lean_dec(v_q_15_);
lean_dec(v_p_14_);
lean_dec(v_S_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0___redArg(lean_object* v_y_17_, lean_object* v_p_18_){
_start:
{
lean_object* v___x_19_; lean_object* v___f_20_; 
v___x_19_ = lean_apply_1(v_y_17_, v_p_18_);
v___f_20_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_20_, 0, v___x_19_);
return v___f_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0(lean_object* v_S_21_, lean_object* v_y_22_, lean_object* v_p_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0___redArg(v_y_22_, v_p_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0___boxed(lean_object* v_S_25_, lean_object* v_y_26_, lean_object* v_p_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_c0(v_S_25_, v_y_26_, v_p_27_);
lean_dec(v_S_25_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_xRep(lean_object* v_p_29_, lean_object* v_c_30_){
_start:
{
lean_object* v___y_32_; lean_object* v___x_36_; uint8_t v___x_37_; 
v___x_36_ = lean_unsigned_to_nat(2u);
v___x_37_ = lean_nat_dec_eq(v_p_29_, v___x_36_);
if (v___x_37_ == 0)
{
lean_object* v___x_38_; 
v___x_38_ = lean_unsigned_to_nat(0u);
v___y_32_ = v___x_38_;
goto v___jp_31_;
}
else
{
lean_object* v___x_39_; 
v___x_39_ = lean_unsigned_to_nat(1u);
v___y_32_ = v___x_39_;
goto v___jp_31_;
}
v___jp_31_:
{
uint8_t v___x_33_; 
v___x_33_ = lean_nat_dec_eq(v_c_30_, v___y_32_);
if (v___x_33_ == 0)
{
lean_object* v___x_34_; 
v___x_34_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_34_;
}
else
{
lean_object* v___x_35_; 
v___x_35_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_35_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_xRep___boxed(lean_object* v_p_40_, lean_object* v_c_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_xRep(v_p_40_, v_c_41_);
lean_dec(v_c_41_);
lean_dec(v_p_40_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_GRep(lean_object* v_p_43_, lean_object* v_q_44_){
_start:
{
uint8_t v___y_46_; lean_object* v___x_49_; uint8_t v___x_50_; uint8_t v___x_51_; 
v___x_49_ = lean_unsigned_to_nat(2u);
v___x_50_ = lean_nat_dec_eq(v_p_43_, v___x_49_);
v___x_51_ = lean_nat_dec_eq(v_q_44_, v___x_49_);
if (v___x_50_ == 0)
{
if (v___x_51_ == 0)
{
lean_object* v___x_52_; 
v___x_52_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_52_;
}
else
{
v___y_46_ = v___x_50_;
goto v___jp_45_;
}
}
else
{
v___y_46_ = v___x_51_;
goto v___jp_45_;
}
v___jp_45_:
{
if (v___y_46_ == 0)
{
lean_object* v___x_47_; 
v___x_47_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_47_;
}
else
{
lean_object* v___x_48_; 
v___x_48_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_48_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_GRep___boxed(lean_object* v_p_53_, lean_object* v_q_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_GRep(v_p_53_, v_q_54_);
lean_dec(v_q_54_);
lean_dec(v_p_53_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e03(lean_object* v_p_56_){
_start:
{
lean_object* v___x_57_; uint8_t v___x_58_; 
v___x_57_ = lean_unsigned_to_nat(0u);
v___x_58_ = lean_nat_dec_eq(v_p_56_, v___x_57_);
if (v___x_58_ == 0)
{
lean_object* v___x_59_; 
v___x_59_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_59_;
}
else
{
lean_object* v___x_60_; 
v___x_60_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_60_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e03___boxed(lean_object* v_p_61_){
_start:
{
lean_object* v_res_62_; 
v_res_62_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e03(v_p_61_);
lean_dec(v_p_61_);
return v_res_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg(lean_object* v_p_63_){
_start:
{
lean_object* v___x_64_; uint8_t v___x_65_; 
v___x_64_ = lean_unsigned_to_nat(0u);
v___x_65_ = lean_nat_dec_eq(v_p_63_, v___x_64_);
if (v___x_65_ == 0)
{
lean_object* v___x_66_; 
v___x_66_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_66_;
}
else
{
lean_object* v___x_67_; 
v___x_67_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_67_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg___boxed(lean_object* v_p_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg(v_p_68_);
lean_dec(v_p_68_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0(lean_object* v_S_70_, lean_object* v_p_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___redArg(v_p_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0___boxed(lean_object* v_S_73_, lean_object* v_p_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2G_e0(v_S_73_, v_p_74_);
lean_dec(v_p_74_);
lean_dec(v_S_73_);
return v_res_75_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2G(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
